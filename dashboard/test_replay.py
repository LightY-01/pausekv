"""Check the state rebuild against the runner's own counters in every Exp2 run.

    .venv/Scripts/python dashboard/test_replay.py
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard.replay import Replay, load_events  # noqa: E402

ok = True
total = Counter()
n_runs = 0
for d in sorted(ROOT.glob("runs/*_exp2*_s[0-9]*")):
    if not (d / "summary.json").exists():
        continue
    rp = Replay(load_events(d))
    bad, ex, final = rp.check_counts()
    all_done = final.count("done") == rp.n
    n_runs += 1
    total.update(bad)
    flag = "" if all_done else "  NOT ALL DONE"
    if any(bad.values()) or not all_done:
        print(f"{d.name}: mismatched events {dict((k, v) for k, v in bad.items() if v)}{flag}  e.g. {ex[:2]}")
    ok &= all_done
print(f"{n_runs} runs; events with a count mismatch, summed over runs: {dict(total)}")
print("all agents done at run end in every run:", ok)
sys.exit(0 if ok else 1)
