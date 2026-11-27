"""Experiment 2 tables: one row per run (policy x waits x link x budget x seed), plus paired latency vs a baseline.

Runs of the same (waits, link, budget, seed) see the same questions, arrival times and tool waits, so per-agent
latency can be compared agent by agent (paired bootstrap CI of the mean difference vs the baseline policy).

    python analysis/exp2_table.py                       # day 2 runs (prefix exp2: per-offload pinning)
    python analysis/exp2_table.py --prefix exp2p        # day 3 runs (pinned pool)
    python analysis/exp2_table.py --prefix exp2p --baseline offload --csv runs/exp2p_table.csv
Run names: <prefix>_<policy>_<waits>_<native|linkN>[_M<budget>]_s<seed>
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ["keep", "timed_keep", "offload", "recompute", "compress", "pausekv"]


def load(runs_dir, prefix="exp2"):
    pat = re.compile(rf"_{prefix}_(.+)_(short|medium|long|mixed)_(native|link\d+)(?:_M([\d.]+))?_s(\d+)$")
    rows = []
    for d in sorted(Path(runs_dir).glob(f"*_{prefix}_*")):
        m = pat.search(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.load(open(d / "summary.json"))
        agents = {a["id"]: a for a in map(json.loads, open(d / "agents.jsonl", encoding="utf-8"))}
        ev = [json.loads(l) for l in open(d / "events.jsonl", encoding="utf-8")]
        smi = [int(re.findall(r"\d+", e["nvidia_smi"].split("\n")[0])[1]) for e in ev if "nvidia_smi" in e]
        rd = [x for a in agents.values() for x in a["resume_delays"]]
        act_s = defaultdict(float)
        for e in ev:
            if e["ev"] == "action":
                act_s[e["action"] if e["reason"] == "pause" else f"{e['reason']}:{e['action']}"] += e["secs"]
        # another job on our GPU: nvidia-smi total clearly above our own peak (reserved + ~0.6 GB context)
        ours = s["peak_reserved_gb"] * 1024 + 600
        n_shared = sum(1 for x in smi if x > ours + 2000)
        # cold-start stall: the first agent's first step normally starts within ~1 s; in some runs (any policy)
        # it took 3-16 s, which delays every later agent and has nothing to do with the policy
        first_start = next((e["t"] for e in ev if e["ev"] == "start"), 0.0)
        rows.append(dict(dir=d.name, policy=m[1], waits=m[2], link=m[3], M=float(m[4] or s["budget_gb"]),
                         seed=int(m[5]), s=s, agents=agents, gpu0_max_mib=max(smi) if smi else None,
                         rd_p95=float(np.percentile(rd, 95)) if rd else 0.0,
                         pause_action_s=sum(act_s.values()),
                         shared_samples=n_shared, first_start_s=first_start,
                         disturbed=n_shared >= 3 or first_start > 3.0))
    return rows


def latest_clean(rows):
    """Newest run per name, unless it was disturbed; then the newest undisturbed one (if any).
    Returns (kept rows, list of dropped disturbed run dirs that had no clean replacement)."""
    by = {}
    for r in sorted(rows, key=lambda r: r["dir"]):
        key = (r["policy"], r["waits"], r["link"], r["M"], r["seed"])
        by.setdefault(key, []).append(r)
    kept, dropped = [], []
    for key, rs in by.items():
        clean = [r for r in rs if not r["disturbed"]]
        if clean:
            kept.append(clean[-1])
        else:
            dropped.append(rs[-1]["dir"])
    return kept, dropped


def paired_ci(a, b, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--prefix", default="exp2", help="exp2 (day 2, per-offload pinning) or exp2p (pinned pool)")
    ap.add_argument("--baseline", default="keep")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows, dropped = latest_clean(load(a.runs, a.prefix))
    if dropped:
        print("DISTURBED (another job on the GPU), no clean re-run, left out:", *dropped, sep="\n  ")
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["waits"], r["link"], r["M"], r["seed"])][r["policy"]] = r
    out = []
    for (waits, link, M, seed), g in sorted(groups.items(), key=lambda kv: (kv[0][3], kv[0][2], kv[0][1], kv[0][0])):
        base = g.get(a.baseline) or g.get("offload")
        print(f"\n== waits={waits}  link={link}  M={M:g} GB  seed={seed}   "
              f"(paired vs {base['policy'] if base else '-'}) ==")
        print(f"{'policy':11s} {'tasks/min':>9s} {'lat mean':>8s} {'p95':>6s} {'dLat [95% CI]':>22s} "
              f"{'queue':>6s} {'resume ms':>9s} {'p95 ms':>7s} {'pause s':>7s} {'preempt':>7s} {'EM':>5s} "
              f"{'peakGB':>6s}  actions")
        for p in POLICIES:
            if p not in g:
                continue
            r, s = g[p], g[p]["s"]
            ci, d = "", (None, None, None)
            if base and r is not base:
                ids = sorted(set(r["agents"]) & set(base["agents"]))
                d = paired_ci([r["agents"][i]["latency"] for i in ids], [base["agents"][i]["latency"] for i in ids])
                ci = f"{d[0]:+6.1f} [{d[1]:+6.1f},{d[2]:+6.1f}]"
            acts = ", ".join(f"{k}:{v}" for k, v in sorted(s["actions"].items(), key=lambda kv: -kv[1]))
            print(f"{p:11s} {s['tasks_per_min']:9.2f} {s['latency_mean']:8.1f} {s['latency_p95']:6.1f} {ci:>22s} "
                  f"{s['queue_wait_mean']:6.1f} {1000 * s['resume_delay_mean']:9.1f} {1000 * r['rd_p95']:7.1f} "
                  f"{r['pause_action_s']:7.1f} {s['preemptions']:7d} {s['em']:5.2f} {s['peak_alloc_gb']:6.1f}  {acts}")
            out.append(dict(waits=waits, link=link, M=M, seed=seed, policy=p, tasks_per_min=s["tasks_per_min"],
                            latency_mean=s["latency_mean"], latency_p95=s["latency_p95"],
                            dlat_vs_base=d[0], dlat_lo=d[1], dlat_hi=d[2], baseline=base["policy"] if base else None,
                            queue_wait_mean=s["queue_wait_mean"], resume_ms=1000 * s["resume_delay_mean"],
                            resume_p95_ms=1000 * r["rd_p95"], pause_action_s=r["pause_action_s"],
                            preemptions=s["preemptions"], em=s["em"], f1=s["f1"], peak_alloc_gb=s["peak_alloc_gb"],
                            pool_misses=s.get("pool_misses"), gpu0_max_mib=r["gpu0_max_mib"],
                            actions=json.dumps(s["actions"]), dir=r["dir"]))
    if not out:
        print("no runs found")
        return
    print(f"\nGPU 0 total memory seen by nvidia-smi: max {max(o['gpu0_max_mib'] or 0 for o in out)} MiB "
          f"(ours alone is ~16-21 GB; much more would mean another job shared the GPU)")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
