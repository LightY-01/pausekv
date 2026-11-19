"""PauseKV dashboard: replay Exp2 runs, compare policies, Exp1 quality. Reads the run folders only.

    .venv/Scripts/python -m streamlit run dashboard/app.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.exp2_table import load as load_exp2, paired_ci  # noqa: E402
from dashboard.replay import (POLICIES, POLICY_COLORS, STATE_COLORS, STATES, Replay,  # noqa: E402
                              action_label, load_events)

RUNS = ROOT / "runs"
st.set_page_config(page_title="PauseKV dashboard", layout="wide")
STATE_SCALE = alt.Scale(domain=STATES, range=STATE_COLORS)
POLICY_SCALE = alt.Scale(domain=POLICIES, range=POLICY_COLORS)


# ------------------------------------------------------------------ data

@st.cache_data(show_spinner="Reading runs ...")
def exp2_rows(prefix):
    return load_exp2(RUNS, prefix)


@st.cache_resource(show_spinner="Reading events ...")
def replay_of(run_dir):
    return Replay(load_events(RUNS / run_dir))


def setting_name(r):
    return f"{r['waits']} waits, {r['link']}, M={r['M']:g} GB, seed {r['seed']}"


# ------------------------------------------------------------------ replay tab

def agent_grid(states, last, title):
    df = pd.DataFrame({"agent": range(len(states)), "state": states, "last action": last})
    df["col"], df["row"] = df.agent % 10, df.agent // 10
    return (alt.Chart(df, title=title).mark_rect(stroke="white", strokeWidth=2, cornerRadius=3)
            .encode(x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None),
                    color=alt.Color("state:N", scale=STATE_SCALE, legend=None),
                    tooltip=["agent", "state", "last action"])
            .properties(height=170))


def usage_chart(rp, t, title, x_max=None):
    x_max = x_max or rp.t_end
    df = pd.DataFrame(rp.usage_series(t), columns=["time", "GB"])
    df["series"] = "KV memory used"
    if rp.budget_gb:
        df = pd.concat([df, pd.DataFrame({"time": [0.0, x_max], "GB": [rp.budget_gb] * 2,
                                          "series": ["budget M"] * 2})])
    return (alt.Chart(df, title=title).mark_line(interpolate="step-after").encode(
        x=alt.X("time:Q", title="time (s)", scale=alt.Scale(domain=[0, x_max])),
        y=alt.Y("GB:Q", title="GB", scale=alt.Scale(domain=[0, (rp.budget_gb or 1) * 1.15])),
        color=alt.Color("series:N", scale=alt.Scale(domain=["KV memory used", "budget M"],
                                                    range=["#0072B2", "#D55E00"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=["KV memory used", "budget M"],
                                                              range=[[1, 0], [5, 4]]), legend=None))
        .properties(height=200))


def show_run(col, run_dir, t, label, x_max=None):
    rp = replay_of(run_dir)
    states, last = rp.at(t)
    c = rp.counters(t)
    with col:
        st.markdown(f"**{label}** · policy `{rp.policy}`")
        m = st.columns(4)
        m[0].metric("Tasks done", f"{c['done']} / {rp.n}")
        m[1].metric("Tasks per minute", f"{c['tasks_per_min']:.2f}")
        m[2].metric("Preemptions", c["preemptions"])
        m[3].metric("Mean resume delay", f"{c['resume_ms']:.0f} ms")
        st.altair_chart(agent_grid(states, last, "Agents (hover for the last action)"), width="stretch")
        st.altair_chart(usage_chart(rp, t, "KV memory used (theoretical bytes) vs budget M", x_max), width="stretch", height=260)
        counts = pd.Series(states).value_counts()
        st.caption(" · ".join(f"{s}: {counts.get(s, 0)}" for s in STATES if counts.get(s, 0)))


def legend():
    chips = "".join(f'<span style="display:inline-block;margin:0 14px 4px 0;white-space:nowrap">'
                    f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:{c};'
                    f'vertical-align:middle;margin-right:5px;border:1px solid #8888"></span>{s}</span>'
                    for s, c in zip(STATES, STATE_COLORS))
    st.markdown(f'<div style="font-size:0.85rem">{chips}</div>', unsafe_allow_html=True)


def tab_replay():
    prefix = st.radio("Runs", ["exp2", "exp2p"], horizontal=True, key="rp_prefix",
                      format_func=lambda p: {"exp2": "day 2 (exp2)", "exp2p": "day 3, pinned pool (exp2p)"}[p])
    rows = exp2_rows(prefix)
    if not rows:
        st.info(f"No finished {prefix} runs in runs/ yet.")
        return
    settings = sorted({setting_name(r) for r in rows})
    default = next((i for i, s in enumerate(settings) if s.startswith("medium waits, native, M=3")), 0)
    c1, c2, c3 = st.columns([2, 1, 1])
    setting = c1.selectbox("Setting", settings, index=default)
    in_set = {r["policy"]: r for r in rows if setting_name(r) == setting}
    pols = [p for p in POLICIES if p in in_set]
    left = c2.selectbox("Left policy", pols, index=pols.index("keep") if "keep" in pols else 0)
    right = c3.selectbox("Right policy (or none)", ["(none)"] + pols,
                         index=1 + pols.index("pausekv") if "pausekv" in pols else 0)
    runs = [in_set[left]["dir"]] + ([in_set[right]["dir"]] if right != "(none)" else [])
    t_end = max(replay_of(d).t_end for d in runs)

    key = "|".join(runs)
    if st.session_state.get("rp_key") != key:
        st.session_state.rp_key, st.session_state.t, st.session_state.playing = key, 0.0, False

    b1, b2, b3 = st.columns([1, 1, 4])
    def toggle():
        st.session_state.playing = not st.session_state.playing
        if st.session_state.playing and st.session_state.t >= t_end:
            st.session_state.t = 0.0

    def restart():
        st.session_state.t = 0.0

    b1.button("⏸ Pause" if st.session_state.playing else "▶ Play", on_click=toggle)
    b2.button("⏮ Restart", on_click=restart)
    speed = b3.select_slider("Speed (simulated seconds per tick)", [1, 2, 5, 10, 20], value=5)
    legend()

    @st.fragment(run_every=0.5 if st.session_state.playing else None)
    def frame():
        if st.session_state.playing:
            st.session_state.t = min(float(st.session_state.t) + speed, t_end)
            if st.session_state.t >= t_end:
                st.session_state.playing = False
                st.rerun()  # whole app: stops the timer, button shows Play again
        t = st.slider("Time (s)", 0.0, float(np.ceil(t_end)), key="t", step=0.5)
        cols = st.columns(len(runs))
        for col, d, lab in zip(cols, runs, [left, right]):
            show_run(col, d, t, lab, t_end)

    frame()


# ------------------------------------------------------------------ compare tab

def tab_compare():
    prefix = st.radio("Runs", ["exp2", "exp2p"], horizontal=True, key="cmp_prefix",
                      format_func=lambda p: {"exp2": "day 2 (exp2)", "exp2p": "day 3, pinned pool (exp2p)"}[p])
    rows = exp2_rows(prefix)
    if not rows:
        st.info(f"No finished {prefix} runs in runs/ yet.")
        return
    settings = sorted({setting_name(r) for r in rows})
    c1, c2 = st.columns([3, 1])
    setting = c1.selectbox("Setting", settings, key="cmp_set")
    g = {r["policy"]: r for r in rows if setting_name(r) == setting}
    base_p = c2.selectbox("Compare latency against", [p for p in POLICIES if p in g],
                          index=[p for p in POLICIES if p in g].index("keep") if "keep" in g else 0)
    base = g[base_p]
    tab = []
    for p in POLICIES:
        if p not in g:
            continue
        r, s = g[p], g[p]["s"]
        d = (np.nan, np.nan, np.nan)
        if r is not base:
            ids = sorted(set(r["agents"]) & set(base["agents"]))
            d = paired_ci([r["agents"][i]["latency"] for i in ids], [base["agents"][i]["latency"] for i in ids])
        tab.append({"policy": p, "tasks per min": s["tasks_per_min"], "mean latency (s)": s["latency_mean"],
                    "p95 latency (s)": s["latency_p95"], f"latency change vs {base_p} (s)": d[0],
                    "95% CI low": d[1], "95% CI high": d[2], "mean resume delay (ms)": 1000 * s["resume_delay_mean"],
                    "time spent on pause actions (s)": r["pause_action_s"], "preemptions": s["preemptions"],
                    "exact match": s["em"],
                    "actions": ", ".join(f"{k} {v}" for k, v in sorted(s["actions"].items(), key=lambda kv: -kv[1]))})
    df = pd.DataFrame(tab)
    for c in (f"latency change vs {base_p} (s)", "95% CI low", "95% CI high"):
        df[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{v:+.1f}")
    st.dataframe(df.style.format({c: "{:.2f}" for c in df.columns if df[c].dtype.kind == "f"}, na_rep="—"),
                 hide_index=True, width="stretch")
    st.caption("Latency change: mean over the 40 agents of (this policy − baseline), same agents, same "
               "arrivals and tool waits; 95% paired bootstrap interval. Negative = faster.")
    ca, cb = st.columns(2)
    for col, y in ((ca, "tasks per min"), (cb, "mean latency (s)")):
        col.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("policy:N", sort=POLICIES), y=f"{y}:Q",
            color=alt.Color("policy:N", scale=POLICY_SCALE, legend=None), tooltip=["policy", y])
            .properties(height=260, title=y), width="stretch")

    st.subheader("What PauseKV chose, per setting")
    am = []
    for r in rows:
        if r["policy"] != "pausekv":
            continue
        tot = sum(r["s"]["actions"].values())
        for k, v in r["s"]["actions"].items():
            reason, act = (k.split(":", 1) if k.split(":", 1)[0] in ("pressure", "preempt", "ttl_expired")
                           else ("pause", k))
            act = action_label({"action": act, "reason": "pause"})
            am.append({"setting": setting_name(r), "action": act, "when": reason, "share": v / tot})
    if am:
        adf = pd.DataFrame(am).groupby(["setting", "action"], as_index=False)["share"].sum()
        st.altair_chart(alt.Chart(adf).mark_bar().encode(
            y=alt.Y("setting:N", title=None, axis=alt.Axis(labelLimit=400)), x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of actions"),
            color=alt.Color("action:N", scale=alt.Scale(scheme="tableau10")),
            tooltip=["setting", "action", alt.Tooltip("share:Q", format=".0%")])
            .properties(height=max(120, 30 * adf.setting.nunique())), width="stretch",
            height=max(160, 30 * adf.setting.nunique() + 60))
        st.caption("Includes actions taken at the pause and later under memory pressure.")


# ------------------------------------------------------------------ Exp1 tab

@st.cache_data(show_spinner="Reading Exp1 runs ...")
def exp1_runs():
    latest = {}
    for d in sorted(RUNS.glob("2*_exp1_Qwen3-8B_*")):
        f = d / "results.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        recs = [r for r in recs if "error" not in r]
        if recs:
            latest[recs[0]["action"]] = (d.name, {r["id"]: r for r in recs})
    judges = defaultdict(dict)  # prompt -> run name -> {id: judge}
    for d in sorted(RUNS.glob("2*_judge*_Qwen3-8B")):
        m = re.search(r"_judge(?:_(\w+?))?_Qwen3-8B$", d.name)
        prompt = (m[1] if m and m[1] else "lenient")
        f = d / "judge.jsonl"
        if f.exists():
            for l in open(f, encoding="utf-8"):
                j = json.loads(l)
                judges[prompt].setdefault(j["run"], {})[j["id"]] = j["judge"]
    return latest, dict(judges)


def tab_exp1():
    latest, judges = exp1_runs()
    if not latest:
        st.info("No Exp1 runs found.")
        return
    base_name = "keep" if "keep" in latest else "recompute"
    _, base = latest[base_name]
    rows = []
    order = ["keep", "recompute", "delayed:0.75", "delayed:0.5", "delayed:0.25", "delayed:0.1",
             "immediate:0.25", "uniform:0.5", "uniform:0.25"]
    for act in sorted(latest, key=lambda a: order.index(a) if a in order else 99):
        name, recs = latest[act]
        ids = sorted(set(recs) & set(base))
        row = {"action": act, "questions": len(recs),
               "exact match": np.mean([recs[i]["em"] for i in recs]), "F1": np.mean([recs[i]["f1"] for i in recs])}
        if act != base_name:
            m, lo, hi = paired_ci([recs[i]["em"] for i in ids], [base[i]["em"] for i in ids])
            row.update({f"EM change vs {base_name}": m, "95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
        for prompt, by_run in sorted(judges.items()):
            if name in by_run:
                row[f"judge ({prompt})"] = np.mean(list(by_run[name].values()))
        row["searches"] = np.mean([recs[i]["n_searches"] for i in recs])
        pk = [p.get("phys_paused") for i in recs for p in recs[i].get("pauses", []) if p.get("phys_paused")]
        row["mean KV tokens while paused"] = np.mean(pk) if pk else np.nan
        row["final KV tokens"] = np.mean([recs[i].get("phys_len", np.nan) for i in recs])
        row["run"] = name
        rows.append(row)
    df = pd.DataFrame(rows)
    first = ["action", "questions", "exact match", f"EM change vs {base_name}", "95% CI", "F1"]
    df = df[[c for c in first if c in df] + [c for c in df if c not in first and c != "run"] + ["run"]]
    st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if df[c].dtype.kind == "f"
                                  and "tokens" not in c and c != "searches"} |
                                 {c: "{:.0f}" for c in df.columns if "tokens" in c} | {"searches": "{:.2f}"},
                                 na_rep="—"), hide_index=True, width="stretch")
    st.caption("One agent at a time, Qwen3-8B, HotpotQA. Paired bootstrap over the same questions. "
               "Uniform compression changes the answer format (full sentences), so its exact match is not a fair "
               "measure; the lenient judge is too generous with long answers.")
    st.altair_chart(alt.Chart(df).mark_bar(color="#0072B2").encode(
        x=alt.X("mean KV tokens while paused:Q"), y=alt.Y("action:N", sort=list(df.action)),
        tooltip=["action", alt.Tooltip("mean KV tokens while paused:Q", format=".0f")])
        .properties(height=30 * len(df), title="KV size kept during a pause"), width="stretch",
        height=30 * len(df) + 90)


# ------------------------------------------------------------------ main

st.title("PauseKV dashboard")
st.caption("What happens to a tool-using agent's KV cache while it waits: keep, offload, recompute or compress.")
t1, t2, t3 = st.tabs(["Replay a run", "Compare policies", "Exp1: accuracy cost"])
with t1:
    tab_replay()
with t2:
    tab_compare()
with t3:
    tab_exp1()
