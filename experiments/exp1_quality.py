"""Experiment 1: accuracy cost of each pause action, one agent at a time, same questions for every setting.

Examples
  uv run python experiments/exp1_quality.py --model models/Qwen3-8B --action keep --n 300 --save_tokens
  uv run python experiments/exp1_quality.py --model models/Qwen3-8B --action delayed:0.25 --n 300
  uv run python experiments/exp1_quality.py --model models/Qwen3-0.6B --action keep --n 5 --debug
Resume a killed run:  ... same args ... --resume runs/<dir>
Results: runs/<dir>/results.jsonl (one line per question, written as it finishes).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.episode import run_episode  # noqa: E402
from pausekv.lm import LM  # noqa: E402
from pausekv.runlog import JsonlWriter, Run  # noqa: E402
from pausekv.tools import Search  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--action", default="keep", help="keep|offload|recompute|delayed:r|immediate:r|uniform:r")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--questions", default="questions.jsonl", help="question file inside --data")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max_searches", type=int, default=6)
    ap.add_argument("--min_searches", type=int, default=0, help="send the agent back to search if it answers earlier")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--mem_fraction", type=float, default=None, help="e.g. 0.30 on the shared server")
    ap.add_argument("--save_tokens", action="store_true", help="store full token trajectories (for the simulator)")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    data = Path(a.data)
    name = a.run_name or f"exp1_{Path(a.model).name}_{a.action.replace(':', '-')}"
    run = Run(name, vars(a), data_files=[data / a.questions, data / "pool.jsonl"],
              debug=a.debug, resume_dir=a.resume)
    log = run.log
    qs = [json.loads(l) for l in open(data / a.questions, encoding="utf-8")][: a.n]
    lm = LM(a.model, dtype=a.dtype, mem_fraction=a.mem_fraction)
    search = Search(data)
    out = JsonlWriter(run.path("results.jsonl"))
    log.info("model=%s action=%s n=%d already_done=%d kv_bytes/token=%d",
             a.model, a.action, len(qs), len(out.done), lm.kv_bytes_per_token)

    em = f1 = cnt = 0
    for i, q in enumerate(qs):
        if q["id"] in out.done:
            continue
        torch.cuda.reset_peak_memory_stats()
        try:
            rec = run_episode(lm, search, q, a.action, a.max_searches, a.max_new, a.top_k, a.save_tokens,
                              min_searches=a.min_searches)
        except torch.cuda.OutOfMemoryError:
            log.exception("OOM on %s", q["id"])
            torch.cuda.empty_cache()
            rec = {"id": q["id"], "action": a.action, "error": "oom", "em": 0.0, "f1": 0.0}
        out.write(rec)
        em += rec["em"]; f1 += rec["f1"]; cnt += 1
        log.info("[%d/%d] %s em=%.0f f1=%.2f searches=%s len=%s/%s %.1fs | running EM=%.3f F1=%.3f",
                 i + 1, len(qs), q["id"], rec["em"], rec["f1"], rec.get("n_searches"), rec.get("phys_len"),
                 rec.get("logical_len"), rec.get("wall_s", 0), em / cnt, f1 / cnt)
    out.close()
    log.info("DONE %s", run.dir)


if __name__ == "__main__":
    main()
