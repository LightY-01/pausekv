"""Paired comparison of Experiment 1 runs against a baseline run (same questions).

    uv run python analysis/paired.py runs/<full_kv_dir> runs/<dir2> runs/<dir3> ...
Prints, per run: EM, F1, acc (normalized gold answer contained in the prediction: robust to answers written
as a sentence), mean searches, final cache length, mean cache held during pauses, and the paired bootstrap
95% CI of the DIFFERENCE vs the baseline.
Only questions present (and error-free) in both runs are compared; the count is printed.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pausekv.episode import normalize_answer  # noqa: E402


def load(d):
    recs = {}
    for l in open(Path(d) / "results.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if "error" not in r:
            g, p = normalize_answer(r["gold"]), normalize_answer(r["pred"])
            r["acc"] = float(bool(g) and (g == p if g in ("yes", "no") else f" {g} " in f" {p} "))
            ps = [x["phys_paused"] for x in r.get("pauses", [])]
            r["pause_kv"] = float(np.mean(ps)) if ps else 0.0
        recs[r["id"]] = r
    return recs


def boot_ci(diff, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (B, len(diff)))
    m = diff[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    base_dir, others = sys.argv[1], sys.argv[2:]
    base = load(base_dir)
    print(f"baseline {base_dir}: n={len(base)}")
    for d in [base_dir] + others:
        r = load(d)
        ids = sorted(i for i in r if i in base and "error" not in r[i] and "error" not in base[i])
        dropped = len(set(r) | set(base)) - len(ids)
        act = next(iter(r.values()))["action"]
        row = [f"{act:14s} n={len(ids):3d} (excluded {dropped})"]
        for m in ("em", "f1", "acc", "n_searches", "phys_len", "pause_kv"):
            a = np.array([r[i][m] for i in ids], float)
            b = np.array([base[i][m] for i in ids], float)
            if d == base_dir:
                row.append(f"{m}={a.mean():.3f}")
            else:
                lo, hi = boot_ci(a - b)
                row.append(f"{m}={a.mean():.3f} (d={(a - b).mean():+.3f} [{lo:+.3f},{hi:+.3f}])")
        print("  ".join(row))


if __name__ == "__main__":
    main()
