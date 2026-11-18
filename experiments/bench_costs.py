"""Cost tables for the controller and the simulator. Run ALONE on the GPU (timings!).

  prefill   : time to (re)build a cache of T tokens  -> Recompute resume cost
  decode    : time per generated token at KV length T
  copy      : GPU->pinned CPU and back, raw tensors 0.1-4 GB, and our real offload()/reload() of a T-token cache
  compress  : time of compress(delayed, r) on a T-token cache

    uv run python experiments/bench_costs.py --model models/Qwen3-8B --mem_fraction 0.30
    uv run python experiments/bench_costs.py --model models/Qwen3-0.6B --lengths 1024 2048 --gb 0.1 0.25 --debug
Output: runs/<dir>/costs.jsonl (every repeat), summary in run.log.
"""
import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.kv import AgentKV, compress, offload, reload  # noqa: E402
from pausekv.lm import LM  # noqa: E402
from pausekv.runlog import JsonlWriter, Run  # noqa: E402


def gpu_busy():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "?"


def sync_time(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, r


def fake_agent(lm, T, rng):
    """Cache of T random tokens split into system / user / 4 turns of (assistant, tool) spans."""
    st = AgentKV()
    ids = rng.integers(1000, 30000, T).tolist()
    sizes = [min(800, T // 8), 60]
    rest = T - sum(sizes)
    turns = 4
    per = rest // turns
    plan = [("system", 0, sizes[0]), ("user", 0, sizes[1])]
    for k in range(1, turns + 1):
        a_n = min(80, per // 4)
        t_n = per - a_n if k < turns else rest - (turns - 1) * per - a_n
        plan += [("assistant", k, a_n), ("tool", k, t_n)]
    pos = 0
    for typ, turn, n in plan:
        st.add_span(typ, turn, 0)
        lm.feed(st, ids[pos:pos + n])
        pos += n
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--mem_fraction", type=float, default=None)
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 12288, 16384])
    ap.add_argument("--gb", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1, 2, 4])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--decode_steps", type=int, default=30)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    run = Run(f"bench_{Path(a.model).name}", vars(a), debug=a.debug)
    log = run.log
    lm = LM(a.model, dtype=a.dtype, mem_fraction=a.mem_fraction)
    out = JsonlWriter(run.path("costs.jsonl"), key="key")
    rng = np.random.default_rng(0)
    summary = []

    def rec(kind, T_or_gb, rep, secs, **extra):
        out.write({"key": f"{kind}|{T_or_gb}|{rep}", "kind": kind, "x": T_or_gb, "rep": rep, "s": secs,
                   "gpu": gpu_busy() if rep == 0 else None, **extra})

    # warm-up
    fake_agent(lm, 512, rng)

    for T in a.lengths:
        # prefill (== recompute resume cost), chunked like the real code
        ts = []
        st = AgentKV(); st.add_span("system", 0, 0)
        lm.feed(st, rng.integers(1000, 30000, T).tolist())  # untimed warm-up for this shape
        del st
        for rep in range(a.repeats):
            ids = rng.integers(1000, 30000, T).tolist()
            st = AgentKV(); st.add_span("system", 0, 0)
            s, _ = sync_time(lambda: lm.feed(st, ids))
            rec("prefill", T, rep, s, tok_per_s=T / s)
            ts.append(s)
            del st
        summary.append(("prefill", T, statistics.median(ts)))

        # decode step at KV length T
        st = fake_agent(lm, T, rng)
        ds = []
        for rep in range(a.repeats):
            t0 = time.perf_counter(); torch.cuda.synchronize()
            for _ in range(a.decode_steps):
                lm.feed(st, [int(rng.integers(1000, 30000))])
            torch.cuda.synchronize()
            s = (time.perf_counter() - t0) / a.decode_steps
            rec("decode_step", T, rep, s)
            ds.append(s)
        summary.append(("decode_step", T, statistics.median(ds)))

        # our offload / reload of a real T-token cache
        offs, rels = [], []
        for rep in range(a.repeats):
            s1, _ = sync_time(lambda: offload(st))
            s2, _ = sync_time(lambda: reload(st, lm.config))
            nbytes = st.phys_len * lm.kv_bytes_per_token
            rec("offload", T, rep, s1, bytes=nbytes)
            rec("reload", T, rep, s2, bytes=nbytes, gbps=nbytes / s2 / 1e9)
            offs.append(s1); rels.append(s2)
        summary += [("offload", T, statistics.median(offs)), ("reload", T, statistics.median(rels))]

        # compression time (delayed, r=0.25 and 0.5) on a fresh copy each time
        for r in (0.5, 0.25):
            cs = []
            for rep in range(a.repeats):
                st2 = fake_agent(lm, T, rng)
                s, removed = sync_time(lambda: compress(st2, lm.config, "delayed", r, cur_turn=5))
                rec(f"compress_delayed_{r}", T, rep, s, removed=removed)
                cs.append(s)
                del st2
            summary.append((f"compress_delayed_{r}", T, statistics.median(cs)))
        del st
        torch.cuda.empty_cache()
        log.info("done T=%d  mem_alloc=%.2f GiB reserved=%.2f GiB", T,
                 torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30)

    # raw pinned copy bandwidth
    for gb in a.gb:
        n = int(gb * 2**30 // 2)
        g = torch.empty(n, dtype=torch.bfloat16, device="cuda")
        c = torch.empty(n, dtype=torch.bfloat16, pin_memory=True)
        d2h, h2d = [], []
        for rep in range(a.repeats):
            s1, _ = sync_time(lambda: c.copy_(g, non_blocking=True))
            s2, _ = sync_time(lambda: g.copy_(c, non_blocking=True))
            rec("raw_d2h", gb, rep, s1, gbps=gb * 2**30 / s1 / 1e9)
            rec("raw_h2d", gb, rep, s2, gbps=gb * 2**30 / s2 / 1e9)
            d2h.append(s1); h2d.append(s2)
        summary += [("raw_d2h", gb, statistics.median(d2h)), ("raw_h2d", gb, statistics.median(h2d))]
        del g, c
        torch.cuda.empty_cache()

    log.info("SUMMARY (median seconds)")
    for kind, x, s in summary:
        log.info("  %-22s %8s  %.5f s", kind, x, s)
    out.close()


if __name__ == "__main__":
    main()
