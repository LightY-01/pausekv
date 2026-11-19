"""Rebuild every agent's state over time from an Exp2 events.jsonl (pure functions, no Streamlit).

State rules (one event changes one agent):
  arrive -> door (waiting for admission)      admit / force_admit / tool_return -> queued (ready for the GPU)
  start / resume -> running                   pause -> paused on GPU
  action offload -> offloaded to CPU          action recompute (any reason) -> dropped (will recompute)
  action delayed:/immediate:/uniform: that freed bytes -> compressed on GPU
  done -> done
"""
import json
from bisect import bisect_right
from pathlib import Path

STATES = ["not arrived", "waiting at door", "queued for GPU", "running", "paused on GPU",
          "paused, compressed", "offloaded to CPU", "dropped (will recompute)", "done"]
# Okabe-Ito (colour-blind safe) + greys
STATE_COLORS = ["#EDEDED", "#C4C4C4", "#F0E442", "#D55E00", "#0072B2",
                "#56B4E9", "#009E73", "#CC79A7", "#8A8A8A"]
POLICIES = ["keep", "timed_keep", "offload", "recompute", "compress", "pausekv"]
POLICY_COLORS = ["#E69F00", "#CC79A7", "#009E73", "#D55E00", "#56B4E9", "#0072B2"]


def load_events(run_dir):
    with open(Path(run_dir) / "events.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def action_label(e):
    """Readable label of an action event, e.g. 'offload', 'pressure: compress 0.25'."""
    act = e["action"]
    if act.startswith(("delayed:", "immediate:", "uniform:")):
        mode, r = act.split(":")
        act = f"compress {r}" if mode == "delayed" else f"compress {r} ({mode})"
    return act if e.get("reason", "pause") == "pause" else f"{e['reason']}: {act}"


def changes(events):
    """List of (t, agent, new_state or None, action label or None, event index), in event order."""
    out = []
    # The runner takes the next agent off the ready queue BEFORE it preempts others to make room for it
    # (preempt / over_budget events come before that agent's start/resume). Show it as running from then.
    nxt_step, j = {}, None
    for i in range(len(events) - 1, -1, -1):
        if events[i]["ev"] in ("start", "resume"):
            j = i
        nxt_step[i] = j
    marked = set()
    for i, e in enumerate(events):
        a, ev = e.get("agent"), e["ev"]
        if a is None:
            continue
        if (ev == "over_budget" or (ev == "action" and e.get("reason") == "preempt")) and nxt_step[i] is not None                 and nxt_step[i] not in marked:
            marked.add(nxt_step[i])
            out.append((e["t"], events[nxt_step[i]]["agent"], "running", None, i))
        st, lab = None, None
        if ev == "arrive":
            st = "waiting at door"
        elif ev in ("admit", "force_admit", "tool_return"):
            st = "queued for GPU"
        elif ev in ("start", "resume"):
            st = "running"
        elif ev == "pause":
            st = "paused on GPU"
        elif ev == "done":
            st = "done"
        elif ev == "action":
            lab = action_label(e)
            act = e["action"]
            if act == "offload":
                st = "offloaded to CPU"
            elif act == "recompute":
                st = "dropped (will recompute)"
            elif act.startswith(("delayed:", "immediate:", "uniform:")) and e.get("freed_gb", 0) > 0:
                st = "paused, compressed"
        if st or lab:
            out.append((e["t"], a, st, lab, i))
    return out


class Replay:
    """States of all agents at any time t (fast lookup by bisect over event times)."""

    def __init__(self, events, n_agents=None):
        self.events = events
        self.ch = changes(events)
        self.n = n_agents or (1 + max((c[1] for c in self.ch), default=-1))
        self.times = [c[0] for c in self.ch]
        self.t_end = events[-1]["t"] if events else 0.0
        start = next((e for e in events if e["ev"] == "run_start"), {})
        self.budget_gb = start.get("budget_gb")
        self.policy = start.get("policy")
        self.ev_t = [e["t"] for e in events]

    def at(self, t):
        """(states list, last action list) after all changes with time <= t."""
        k = bisect_right(self.times, t)
        st = ["not arrived"] * self.n
        last = [""] * self.n
        for _, a, s, lab, _i in self.ch[:k]:
            if s:
                st[a] = s
            if lab:
                last[a] = lab
        return st, last

    def counters(self, t):
        t = min(t, self.t_end)  # a finished run stops its clock (tasks/min uses its own makespan)
        k = bisect_right(self.ev_t, t)
        ev = self.events[:k]
        done = sum(1 for e in ev if e["ev"] == "done")
        pre = sum(1 for e in ev if e["ev"] == "action" and e.get("reason") == "preempt")
        rd = [e["resume_s"] for e in ev if e["ev"] == "resume"]
        lat = [e["latency"] for e in ev if e["ev"] == "done"]
        return {"done": done, "tasks_per_min": 60 * done / t if t > 0 else 0.0, "preemptions": pre,
                "resume_ms": 1000 * sum(rd) / len(rd) if rd else 0.0,
                "latency_mean": sum(lat) / len(lat) if lat else None,
                "usage_gb": ev[-1].get("usage_gb", 0.0) if ev else 0.0}

    def usage_series(self, t=None):
        return [(e["t"], e["usage_gb"]) for e in self.events
                if "usage_gb" in e and (t is None or e["t"] <= t)]

    def check_counts(self):
        """Compare rebuilt state counts with the runner's own counters at every event.
        Returns dict field -> number of events where they differ (and the first few examples)."""
        st = ["not arrived"] * self.n
        by_idx = {}
        for c in self.ch:
            by_idx.setdefault(c[4], []).append(c)
        bad = {"n_paused_gpu": 0, "n_paused_cpu": 0, "n_ready": 0, "n_admission": 0, "n_done": 0}
        examples = []
        for i, e in enumerate(self.events):
            for c in by_idx.get(i, []):
                if c[2]:
                    st[c[1]] = c[2]
            if "n_ready" not in e:
                continue
            mine = {"n_paused_gpu": sum(s in ("paused on GPU", "paused, compressed") for s in st),
                    "n_paused_cpu": st.count("offloaded to CPU"),
                    "n_ready": st.count("queued for GPU"),
                    "n_admission": st.count("waiting at door"),
                    "n_done": st.count("done")}
            for k, v in mine.items():
                if v != e[k]:
                    bad[k] += 1
                    if len(examples) < 5:
                        examples.append((e["n"], e["ev"], k, v, e[k]))
        return bad, examples, st
