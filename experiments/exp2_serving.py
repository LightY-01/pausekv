"""Experiment 2: many agents, one GPU worker, a fixed KV memory budget. Real model, real wall clock.

Design (README 9.9): no batching. One GPU step = one agent runs until its next tool call.
Tool calls "run" in parallel: each returns after a sampled wait (same waits for every policy, seeded).
The manager enforces a KV budget M on THEORETICAL bytes (phys slots x bytes/token), like a block manager.
Admission: a new agent is admitted when usage + reserve <= M.
Fallback preemption (all policies, vLLM-style): if a ready agent cannot fit, drop paused GPU caches
(the agent recomputes later). Counted and logged.

Policies: keep | timed_keep | offload | recompute | compress (delayed:r) | pausekv

    uv run python experiments/exp2_serving.py --model models/Qwen3-8B --policy keep --waits medium --budget_gb 3
    uv run python experiments/exp2_serving.py --model models/Qwen3-0.6B --policy pausekv --n_agents 6 --budget_gb 0.3 --waits short --debug
Outputs: events.jsonl (every event; the dashboard replays it), agents.jsonl (one line per finished agent), summary.json
"""
import argparse
import heapq
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.agent import Agent  # noqa: E402
from pausekv.controller import Controller, CostModel  # noqa: E402
from pausekv.episode import exact_match, f1_score  # noqa: E402
from pausekv.kv import PinnedPool, compress, drop, offload, reload, slots_after_compress  # noqa: E402
from pausekv.lm import LM  # noqa: E402
from pausekv.runlog import JsonlWriter, Run  # noqa: E402
from pausekv.tools import Search  # noqa: E402

WAITS = {"short": (0.5, 2.0), "medium": (2.0, 10.0), "long": (10.0, 60.0)}


class Rt:
    """Runtime state of one agent in the runner."""

    def __init__(self, idx, q, arrive):
        self.idx, self.q, self.arrive = idx, q, arrive
        self.agent = None
        self.state = "arriving"   # waiting_admission | ready | running | paused | done
        self.tool_text = None
        self.tool_type = None
        self.ready_at = None
        self.pause_action = None
        self.admit_t = self.done_t = None
        self.actions, self.preempted, self.resume_delays, self.queue_waits = [], 0, [], []
        self.ttl_gen = 0
        self.expect_back = 0.0


def warmup(lm, search, pool, questions_path, a, log):
    """One untimed agent (the first question of the file, outside the q_offset workload) through every GPU code
    path the runner uses: prefill + decode, offload + reload, delayed compression, drop + rebuild. Without it the
    first model step (3-15 s in some runs) and the first compression (0.4-8.5 s) pay one-time CUDA set-up costs
    inside the measured run, and with one GPU worker that delay hits every agent. Never fatal."""
    t = time.perf_counter()
    try:
        q = json.loads(open(questions_path, encoding="utf-8").readline())["question"]
        ag = Agent(lm, q, max_searches=3, max_new=a.max_new, min_searches=3)
        ag.start()
        did = ["prefill+decode"]
        tools = 0
        for _ in range(8):  # two tool turns, so delayed compression has an older turn to work on
            kind, payload = ag.run_until_pause()
            if kind == "nudge":
                ag.nudge()
                continue
            if kind != "tool":
                break
            hits = search.search(payload, a.top_k) if payload else []
            ag.resume(search.format(hits) if hits else "No results. Write a search query.")
            tools += 1
            if tools == 2:
                break
        did.append(f"{tools} tool turns")
        # every pause path, whatever the model did above (the cache exists in all cases)
        offload(ag.kv, pool=pool)
        torch.cuda.synchronize()
        reload(ag.kv, lm.config)
        did.append("offload+reload")
        compress(ag.kv, lm.config, "delayed", float(a.compress_r), ag.turn)
        did.append(f"compress ({ag.kv.logical_len}->{ag.kv.phys_len} slots)")
        drop(ag.kv)
        lm.rebuild(ag.kv)
        did.append("rebuild")
        torch.cuda.synchronize()
        drop(ag.kv)
        log.info("warm-up ran: %s", ", ".join(did))
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up failed (%s: %s); continuing without it", type(e).__name__, str(e)[:300])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--policy", required=True, help="keep|timed_keep|offload|recompute|compress|pausekv")
    ap.add_argument("--waits", default="medium", help="short|medium|long|mixed")
    ap.add_argument("--budget_gb", type=float, required=True, help="KV budget M (theoretical bytes)")
    ap.add_argument("--n_agents", type=int, default=40)
    ap.add_argument("--arrival_mean_s", type=float, default=2.0, help="mean gap between arrivals (exponential)")
    ap.add_argument("--q_offset", type=int, default=0, help="use questions [q_offset, q_offset+n_agents)")
    ap.add_argument("--compress_r", type=float, default=0.25)
    ap.add_argument("--compress_mode", default="delayed")
    ap.add_argument("--dq_json", default=None, help='accuracy drops from Exp1, e.g. {"delayed:0.5":0.01,"delayed:0.25":0.04}')
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--costs", default=None, help="costs.jsonl from bench_costs.py")
    ap.add_argument("--link_gbps", type=float, default=None,
                    help="EMULATE a slower CPU<->GPU link: offload/reload sleep until bytes/link_gbps has passed")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.25], help="compression ratios PauseKV may use")
    ap.add_argument("--reserve_tokens", type=int, default=2500, help="admission headroom per new agent")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--questions", default="questions.jsonl", help="question file inside --data")
    ap.add_argument("--max_searches", type=int, default=6)
    ap.add_argument("--min_searches", type=int, default=0)
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--mem_fraction", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seeds arrivals, tool waits and tool types")
    ap.add_argument("--pinned_gb", type=float, default=40,
                    help="pinned host pool for offloads, pinned once before the clock starts (0 = old per-offload pinning)")
    ap.add_argument("--warmup", action="store_true",
                    help="before the clock starts, run one untimed agent through prefill, decode, offload/reload, "
                         "compress and rebuild (removes first-call CUDA set-up stalls from the measured run)")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    data = Path(a.data)
    name = a.run_name or f"exp2_{Path(a.model).name}_{a.policy}_{a.waits}_M{a.budget_gb:g}"
    run = Run(name, vars(a), data_files=[data / a.questions, data / "pool.jsonl"], debug=a.debug)
    log = run.log
    qs = [json.loads(l) for l in open(data / a.questions, encoding="utf-8")][a.q_offset: a.q_offset + a.n_agents]
    lm = LM(a.model, dtype=a.dtype, mem_fraction=a.mem_fraction)
    search = Search(data)
    bpt = lm.kv_bytes_per_token
    M = a.budget_gb * 2**30
    cost = CostModel(a.costs, link_gbps=a.link_gbps)
    dq = json.loads(Path(a.dq_json).read_text()) if a.dq_json and Path(a.dq_json).exists() else \
        (json.loads(a.dq_json) if a.dq_json else {})
    ctrl = Controller(cost, dq, eps=a.eps, ratios=tuple(a.ratios), mode=a.compress_mode)
    pool, gb = None, a.pinned_gb
    while gb >= 1 and pool is None:  # if pinning that much fails, try half (recorded in summary)
        try:
            pool = PinnedPool(int(gb * 1e9))
        except RuntimeError as e:
            log.warning("pinning %.0f GB failed (%s); trying %.0f GB", gb, str(e)[:200], gb / 2)
            gb /= 2
    if pool:
        log.info("pinned pool %.0f GB ready in %.1f s", gb, pool.pin_s)
    if a.warmup:
        warmup_s = warmup(lm, search, pool, data / a.questions, a, log)
        log.info("warm-up done in %.1f s", warmup_s)
    events = JsonlWriter(run.path("events.jsonl"), key="n")
    agents_out = JsonlWriter(run.path("agents.jsonl"), key="idx")

    # ---- workload: identical for every policy given the seed
    rng = np.random.default_rng(a.seed)
    gaps = rng.exponential(a.arrival_mean_s, len(qs))
    gaps[0] = 0.0
    arrivals = np.cumsum(gaps)
    wait_rng = np.random.default_rng(a.seed + 1)
    # pre-sample per (agent, call) tool type and wait so all policies see the same waits
    plan = {}
    for i in range(len(qs)):
        for c in range(a.max_searches + 1):
            t = a.waits if a.waits != "mixed" else ["short", "medium", "long"][int(wait_rng.integers(3))]
            lo, hi = WAITS[t]
            plan[(i, c)] = (t, float(wait_rng.uniform(lo, hi)))
    mean_wait = {t: sum(WAITS[t]) / 2 for t in WAITS}

    rts = [Rt(i, q, float(arrivals[i])) for i, q in enumerate(qs)]
    T0 = time.perf_counter()
    now = lambda: time.perf_counter() - T0  # noqa: E731
    timers = []  # heap of (time, seq, kind, idx, gen)
    seq = 0
    for r in rts:
        heapq.heappush(timers, (r.arrive, seq, "arrive", r.idx, 0)); seq += 1
    admission, ready = [], []
    nsmi_last = -1e9
    ev_n = 0

    def gpu_bytes(r):
        return r.agent.kv.phys_len * bpt if (r.agent and r.agent.kv.where == "gpu") else 0

    def usage():
        return sum(gpu_bytes(r) for r in rts)

    def emit(kind, r=None, **kw):
        nonlocal ev_n, nsmi_last
        rec = {"n": ev_n, "t": round(now(), 4), "ev": kind, "agent": None if r is None else r.idx,
               "usage_gb": round(usage() / 2**30, 4), "alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
               "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
               "n_admission": len(admission), "n_ready": len(ready),
               "n_paused_gpu": sum(1 for x in rts if x.state == "paused" and x.agent and x.agent.kv.where == "gpu"),
               "n_paused_cpu": sum(1 for x in rts if x.state == "paused" and x.agent and x.agent.kv.where == "cpu"),
               "n_done": sum(1 for x in rts if x.state == "done"), **kw}
        if now() - nsmi_last > 10:
            nsmi_last = now()
            try:
                rec["nvidia_smi"] = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5).stdout.strip()
            except Exception:
                pass
        events.write(rec)
        ev_n += 1

    def need_bytes(r):
        """Bytes this agent needs on GPU for its next step (after resume + new chunk + generation)."""
        if r.agent is None:
            return a.reserve_tokens * bpt
        kv = r.agent.kv
        base = kv.phys_len if kv.where in ("gpu", "cpu") else kv.logical_len
        return (base + a.reserve_tokens) * bpt

    def free_for(r_needing, needed):
        """Fallback preemption: drop paused GPU caches (largest first) until `needed` fits."""
        cands = sorted((x for x in rts if x is not r_needing and x.state == "paused" and gpu_bytes(x) > 0),
                       key=gpu_bytes, reverse=True)
        for x in cands:
            if usage() - gpu_bytes(r_needing) + needed <= M:
                break
            if a.policy == "pausekv":  # controller picks the cheapest way to free it
                S, T = gpu_bytes(x), x.agent.kv.logical_len
                act = "offload" if cost.reload_s(S) <= cost.prefill_s(T) else "recompute"
            else:
                act = "recompute"
            apply_action(x, act, reason="preempt")
            x.preempted += 1

    def emulate_link(nbytes, measured_s):
        if a.link_gbps:
            time.sleep(max(0.0, nbytes / (a.link_gbps * 1e9) - measured_s))

    def apply_action(r, act, reason="pause"):
        kv = r.agent.kv
        t = time.perf_counter()
        before = gpu_bytes(r)
        if act == "offload" and kv.where == "gpu":
            offload(kv, pool=pool)
            emulate_link(before, time.perf_counter() - t)
        elif act == "recompute" and kv.where in ("gpu", "cpu"):
            drop(kv)
        elif act.startswith(("delayed", "immediate", "uniform")) and kv.where == "gpu":
            mode, rr = act.split(":")
            compress(kv, lm.config, mode, float(rr), r.agent.turn)
        torch.cuda.synchronize()
        r.actions.append(act if reason == "pause" else f"{reason}:{act}")
        emit("action", r, action=act, reason=reason, freed_gb=round((before - gpu_bytes(r)) / 2**30, 4),
             secs=round(time.perf_counter() - t, 4))

    def deficit():
        d = 0
        if admission:
            d += a.reserve_tokens * bpt
        for i in ready:
            d += max(0, need_bytes(rts[i]) - gpu_bytes(rts[i]))
        return d - (M - usage())

    def decide_pause(r):
        kv = r.agent.kv
        p = a.policy
        if p in ("keep", "timed_keep"):
            return "keep"
        if p in ("offload", "recompute"):
            return p
        if p == "compress":
            return f"{a.compress_mode}:{a.compress_r}"
        # pausekv
        S, T = gpu_bytes(r), kv.logical_len
        cb = {rr: slots_after_compress(kv, a.compress_mode, rr, r.agent.turn) * bpt for rr in ctrl.ratios}
        name_, held, delay, dqv = ctrl.decide(S, T, cb, deficit())
        return name_

    def handle_pressure():
        """PauseKV only: re-decide paused GPU caches when someone is waiting for memory."""
        if a.policy != "pausekv":
            return
        paused = [x for x in rts if x.state == "paused" and gpu_bytes(x) > 0]
        for x in sorted(paused, key=lambda x: (x.expect_back - now(), gpu_bytes(x)), reverse=True):
            d = deficit()
            if d <= 0:
                break
            kv = x.agent.kv
            cb = {rr: slots_after_compress(kv, a.compress_mode, rr, x.agent.turn) * bpt for rr in ctrl.ratios}
            act = ctrl.decide(gpu_bytes(x), kv.logical_len, cb, d)[0]
            if act != "keep":
                apply_action(x, act, reason="pressure")

    def gpu_step(r):
        """Resume (if needed) and run the agent until its next pause or the end."""
        st = now()
        needed = need_bytes(r)
        if usage() - gpu_bytes(r) + needed > M:
            free_for(r, needed)
        if usage() - gpu_bytes(r) + needed > M:
            emit("over_budget", r, needed_gb=round(needed / 2**30, 3))
        r.state = "running"
        if r.agent is None:
            r.agent = Agent(lm, r.q["question"], max_searches=a.max_searches, max_new=a.max_new,
                            min_searches=a.min_searches)
            r.agent.start()
            emit("start", r)
        else:
            kv = r.agent.kv
            t = time.perf_counter()
            if kv.where == "cpu":
                reload(kv, lm.config)
                emulate_link(kv.phys_len * bpt, time.perf_counter() - t)
            elif kv.where == "dropped":
                lm.rebuild(kv)
            torch.cuda.synchronize()
            rd = time.perf_counter() - t
            r.resume_delays.append(rd)
            r.queue_waits.append(st - r.ready_at)
            r.agent.resume(r.tool_text)
            emit("resume", r, resume_s=round(rd, 4), queue_wait_s=round(st - r.ready_at, 4))
        while True:
            kind, payload = r.agent.run_until_pause()
            if kind == "limit":
                r.agent.force_answer()
                continue
            if kind == "nudge":
                r.agent.nudge()
                continue
            break
        if kind == "done":
            r.state, r.done_t = "done", now()
            drop(r.agent.kv)
            rec = {"idx": r.idx, "id": r.q["id"], "pred": payload, "gold": r.q["answer"],
                   "em": exact_match(payload, r.q["answer"]), "f1": f1_score(payload, r.q["answer"]),
                   "arrive": r.arrive, "admit": r.admit_t, "done": r.done_t, "latency": r.done_t - r.arrive,
                   "n_searches": r.agent.n_searches, "logical_len": r.agent.kv.logical_len,
                   "actions": r.actions, "preempted": r.preempted, "resume_delays": r.resume_delays,
                   "queue_waits": r.queue_waits, "gen_tokens": r.agent.gen_tokens}
            agents_out.write(rec)
            emit("done", r, em=rec["em"], latency=round(rec["latency"], 3))
            return
        # pause: run the tool now (BM25 is instant), its result "arrives" after the planned wait
        nonlocal seq
        hits = search.search(payload, a.top_k) if payload else []
        r.tool_text = search.format(hits) if hits else "No results. Write a search query."
        r.tool_type, wait = plan[(r.idx, r.agent.n_searches - 1)]
        r.state = "paused"
        r.expect_back = now() + mean_wait[r.tool_type]  # the controller knows the tool type, not the real wait
        emit("pause", r, tool_type=r.tool_type, wait_s=round(wait, 3), phys=r.agent.kv.phys_len,
             logical=r.agent.kv.logical_len, slots=r.agent.kv.slots_by_type())
        act = decide_pause(r)
        apply_action(r, act)
        heapq.heappush(timers, (now() + wait, seq, "tool_return", r.idx, 0)); seq += 1
        if a.policy == "timed_keep":
            r.ttl_gen += 1
            heapq.heappush(timers, (now() + mean_wait[r.tool_type], seq, "ttl", r.idx, r.ttl_gen)); seq += 1

    log.info("policy=%s waits=%s M=%.2fGiB (%.0f tokens) agents=%d bytes/token=%d",
             a.policy, a.waits, a.budget_gb, M / bpt, len(rts), bpt)
    emit("run_start", budget_gb=a.budget_gb, policy=a.policy, waits=a.waits)
    while any(r.state != "done" for r in rts):
        # 1) fire due timers
        while timers and timers[0][0] <= now():
            _, _, kind, idx, gen = heapq.heappop(timers)
            r = rts[idx]
            if kind == "arrive":
                r.state = "waiting_admission"
                admission.append(idx)
                emit("arrive", r)
            elif kind == "tool_return":
                r.state, r.ready_at = "ready", now()
                ready.append(idx)
                emit("tool_return", r)
            elif kind == "ttl" and r.state == "paused" and gen == r.ttl_gen and gpu_bytes(r) > 0:
                apply_action(r, "recompute", reason="ttl_expired")
        # 2) admission (FIFO)
        while admission and usage() + a.reserve_tokens * bpt <= M:
            r = rts[admission.pop(0)]
            r.state, r.admit_t, r.ready_at = "ready", now(), now()
            ready.append(r.idx)
            emit("admit", r)
        handle_pressure()
        # 3) one GPU step, or sleep until the next timer
        if ready:
            gpu_step(rts[ready.pop(0)])
        elif timers:
            time.sleep(max(0.0, min(timers[0][0] - now(), 0.05)))
        else:
            # nothing ready, nothing pending, but admission blocked: force-admit to avoid deadlock
            if admission:
                r = rts[admission.pop(0)]
                r.state, r.admit_t, r.ready_at = "ready", now(), now()
                ready.append(r.idx)
                emit("force_admit", r)
    makespan = now()
    emit("run_end")
    done = [json.loads(l) for l in open(run.path("agents.jsonl"), encoding="utf-8")]
    lat = np.array([d["latency"] for d in done])
    acts = {}
    action_secs = {}
    for e in map(json.loads, open(run.path("events.jsonl"), encoding="utf-8")):
        if e["ev"] == "action":
            k = e["action"] if e["reason"] == "pause" else f"{e['reason']}:{e['action']}"
            action_secs[k] = round(action_secs.get(k, 0.0) + e["secs"], 3)
    for d in done:
        for x in d["actions"]:
            acts[x] = acts.get(x, 0) + 1
    summary = {"policy": a.policy, "waits": a.waits, "budget_gb": a.budget_gb, "n": len(done),
               "makespan_s": makespan, "tasks_per_min": 60 * len(done) / makespan,
               "latency_mean": float(lat.mean()), "latency_p95": float(np.percentile(lat, 95)),
               "em": float(np.mean([d["em"] for d in done])), "f1": float(np.mean([d["f1"] for d in done])),
               "searches_mean": float(np.mean([d["n_searches"] for d in done])),
               "preemptions": int(sum(d["preempted"] for d in done)), "actions": acts,
               "resume_delay_mean": float(np.mean([x for d in done for x in d["resume_delays"]] or [0])),
               "queue_wait_mean": float(np.mean([x for d in done for x in d["queue_waits"]] or [0])),
               "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
               "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
               "action_secs": action_secs,
               "pinned_gb": gb if pool else 0, "pool_pin_s": pool.pin_s if pool else None,
               "pool_misses": pool.misses if pool else None,
               "pool_peak_gb": pool.used_peak / 1e9 if pool else None}
    run.path("summary.json").write_text(json.dumps(summary, indent=2))
    log.info("SUMMARY %s", json.dumps(summary))
    events.close(); agents_out.close()


if __name__ == "__main__":
    main()
