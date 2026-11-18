"""Correctness test B (the ladder): real agent episodes, every action vs Keep.

Gates (README Section 11):
  offload, delayed:1.0, uniform:1.0 : identical trajectories (same tensors) in any dtype
  recompute                         : identical trajectories in float32 (proves the code is right).
                                      In bf16 it is reported only: re-prefilling in big chunks rounds
                                      differently from token-by-token decoding (measured noise floor).
  delayed:0.9, uniform:0.9  : reported only (small changes expected)

    uv run python tests/ladder.py --model models/Qwen3-0.6B --n 10 --debug
    uv run python tests/ladder.py --model models/Qwen3-8B --n 30 --mem_fraction 0.30
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.episode import run_episode  # noqa: E402
from pausekv.lm import LM  # noqa: E402
from pausekv.runlog import JsonlWriter, Run  # noqa: E402
from pausekv.tools import Search  # noqa: E402

ACTIONS = ["keep", "recompute", "offload", "delayed:1.0", "uniform:1.0", "delayed:0.9", "uniform:0.9"]
GATES = {"offload": ("traj", 1.0), "delayed:1.0": ("traj", 1.0), "uniform:1.0": ("traj", 1.0)}
FP32_GATES = {"recompute": ("traj", 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--questions", default="questions.jsonl", help="question file inside --data")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--mem_fraction", type=float, default=None)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--min_searches", type=int, default=3, help="forces multi-turn episodes so compression triggers")
    ap.add_argument("--actions", nargs="+", default=ACTIONS, help="subset to run; keep is always run first")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    run = Run(f"ladder_{Path(a.model).name}", vars(a), data_files=[data / a.questions, data / "pool.jsonl"],
              debug=a.debug)
    log = run.log
    qs = [json.loads(l) for l in open(data / a.questions, encoding="utf-8")][: a.n]
    lm = LM(a.model, dtype=a.dtype, mem_fraction=a.mem_fraction)
    search = Search(data)
    out = JsonlWriter(run.path("ladder.jsonl"), key="key")

    gates = {**GATES, **(FP32_GATES if a.dtype == "float32" else {})}
    acts = ["keep"] + [x for x in a.actions if x != "keep"]
    same_ans = {x: 0 for x in acts[1:]}
    same_traj = {x: 0 for x in acts[1:]}
    for q in qs:
        ref = None
        for act in acts:
            rec = run_episode(lm, search, q, act, max_new=a.max_new, save_tokens=True, min_searches=a.min_searches)
            if act == "keep":
                ref = rec
            else:
                same_ans[act] += rec["pred"] == ref["pred"]
                same_traj[act] += rec["tokens"] == ref["tokens"]
            slim = {k: v for k, v in rec.items() if k not in ("tokens", "messages", "spans")}
            slim["key"] = f"{q['id']}|{act}"
            slim["same_answer_as_keep"] = rec["pred"] == ref["pred"]
            slim["same_traj_as_keep"] = rec["tokens"] == ref["tokens"]
            out.write(slim)
            log.info("%s %-12s pred=%r em=%.0f searches=%d len=%d/%d same_ans=%s same_traj=%s",
                     q["id"], act, rec["pred"][:40], rec["em"], rec["n_searches"], rec["phys_len"],
                     rec["logical_len"], slim["same_answer_as_keep"], slim["same_traj_as_keep"])
    n = len(qs)
    ok = True
    for act in acts[1:]:
        line = f"{act:12s} same answer {same_ans[act]}/{n}  identical trajectory {same_traj[act]}/{n}"
        if act in gates:
            kind, thr = gates[act]
            val = (same_ans if kind == "answer" else same_traj)[act] / n
            passed = val >= thr
            ok &= passed
            line = ("PASS " if passed else "FAIL ") + line
        else:
            line = "info " + line
        log.info(line)
    log.info("LADDER %s  (run dir %s)", "ALL GATES PASS" if ok else "GATE FAILED", run.dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
