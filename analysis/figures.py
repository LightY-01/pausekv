"""Figures (PDF) and LaTeX tables for the report, built only from run directories.

    .venv/Scripts/python analysis/figures.py                      # Exp2 from day 2 (prefix exp2)
    .venv/Scripts/python analysis/figures.py --exp2_prefix exp2p  # Exp2 from day 3 (pinned pool)
Writes to --out (default report/, gitignored): figs/*.pdf and gen/*.tex, plus gen/sources.txt listing every
run dir each number came from. Missing inputs (e.g. no link sweep yet) are skipped with a message.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.exp2_table import load as load_exp2, paired_ci  # noqa: E402
from analysis.paired import boot_ci, load as load_exp1  # noqa: E402

# Reference categorical palette, fixed order (dataviz skill, references/palette.md, light mode).
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
POLICIES = ["keep", "timed_keep", "offload", "recompute", "compress", "pausekv"]
PCOL = dict(zip(POLICIES, CAT))
PLABEL = {"keep": "Keep", "timed_keep": "Timed keep", "offload": "Offload", "recompute": "Recompute",
          "compress": "Compress", "pausekv": "PauseKV"}
PMARK = {"keep": "o", "timed_keep": "v", "offload": "s", "recompute": "D", "compress": "^", "pausekv": "*"}
TYPES = ["system", "user", "assistant", "tool"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
})

SOURCES = []


def save(fig, path):
    fig.savefig(path)
    png = path.parent / "png"
    png.mkdir(exist_ok=True)
    fig.savefig(png / (path.stem + ".png"), dpi=130)
    plt.close(fig)


def src(tag, d):
    SOURCES.append(f"{tag}: {d}")


# ------------------------------------------------------------------ Exp1
def exp1_runs(runs):
    """Latest complete run per action for the 8B."""
    by = {}
    for d in sorted(Path(runs).glob("*_exp1_Qwen3-8B_*")):
        f = d / "results.jsonl"
        if not f.exists() or "debug" in d.parts:
            continue
        n = sum(1 for _ in open(f, encoding="utf-8"))
        if n < 400:
            continue
        action = json.load(open(d / "config.json"))["action"]
        by[action] = d  # sorted by timestamp -> latest wins
    return by


def judge_scores(runs):
    """{run_dir_name: {id: judge}} from the newest strict judge run, else the lenient one."""
    for kind in ("judge_strict_", "judge_Qwen3"):
        ds = sorted(d for d in Path(runs).glob(f"*_{kind}*") if (d / "judge.jsonl").exists())
        if ds:
            out = defaultdict(dict)
            for l in open(ds[-1] / "judge.jsonl", encoding="utf-8"):
                r = json.loads(l)
                out[r["run"]][r["id"]] = r["judge"]
            src("judge", ds[-1].name)
            return out, ("strict" if "strict" in kind else "lenient")
    return {}, None


def exp1(runs, out):
    by = exp1_runs(runs)
    if "keep" not in by:
        print("exp1: no keep run, skipped")
        return
    J, jkind = judge_scores(runs)
    base = load_exp1(by["keep"])
    rows = []
    order = ["keep", "recompute", "delayed:0.75", "delayed:0.5", "delayed:0.25", "delayed:0.1",
             "immediate:0.25", "uniform:0.5", "uniform:0.25"]
    for act in order:
        if act not in by:
            continue
        src(f"exp1 {act}", by[act].name)
        R = load_exp1(by[act])
        ids = [i for i in R if i in base and "error" not in R[i] and "error" not in base[i]]
        row = dict(action=act, n=len(ids))
        for m in ("em", "f1"):
            a = np.array([R[i][m] for i in ids]); b = np.array([base[i][m] for i in ids])
            row[m] = a.mean(); row["d" + m] = (a - b).mean(); row["d" + m + "_ci"] = boot_ci(a - b)
        jr, jb = J.get(by[act].name, {}), J.get(by["keep"].name, {})
        jid = [i for i in ids if i in jr and i in jb]
        if jid:
            a = np.array([jr[i] for i in jid]); b = np.array([jb[i] for i in jid])
            row["judge"] = a.mean(); row["djudge"] = (a - b).mean(); row["djudge_ci"] = boot_ci(a - b)
        row["searches"] = np.mean([R[i]["n_searches"] for i in ids])
        row["pause_kv"] = np.mean([R[i]["pause_kv"] for i in ids])
        row["final_phys"] = np.mean([R[i]["phys_len"] for i in ids])
        row["final_logical"] = np.mean([R[i]["logical_len"] for i in ids])
        rows.append(row)

    # table
    name = {"keep": "Keep (full cache)", "recompute": "Recompute"}
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Pause action & EM & $\Delta$EM [95\% CI] & F1 & Judge" + (f" ({jkind})" if jkind else "")
             + r" & Searches & KV in pause \\", r"\midrule"]
    for r in rows:
        a = r["action"]
        lab = name.get(a) or (a.split(":")[0].capitalize() + f", $r={a.split(':')[1]}$")
        d = "--" if a == "keep" else f"{100 * r['dem']:+.1f} [{100 * r['dem_ci'][0]:+.1f}, {100 * r['dem_ci'][1]:+.1f}]"
        j = f"{100 * r['judge']:.1f}" if "judge" in r else "--"
        kv = f"{r['pause_kv']:,.0f}".replace(",", "{,}")
        lines.append(f"{lab} & {100 * r['em']:.1f} & {d} & {100 * r['f1']:.1f} & {j} & {r['searches']:.2f} & {kv} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "gen" / "exp1_table.tex").write_text("\n".join(lines) + "\n")

    # figure: delta EM vs keep ratio (delayed line, immediate point), and KV held during pause
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    R = {r["action"]: r for r in rows}
    for mode, col, mk in (("delayed", CAT[0], "o"), ("immediate", CAT[1], "s")):
        xs = [x for x in (1.0, 0.75, 0.5, 0.25, 0.1) if (f"{mode}:{x}" in R or x == 1.0)]
        pts = [(1.0, 0.0, (0, 0), R["keep"]["pause_kv"])] if mode == "delayed" else []
        pts += [(x, R[k]["dem"], R[k]["dem_ci"], R[k]["pause_kv"]) for x in xs if (k := f"{mode}:{x}") in R]
        if not pts:
            continue
        x, y, ci, kv = zip(*pts)
        y = 100 * np.array(y); lo = y - 100 * np.array([c[0] for c in ci]); hi = 100 * np.array([c[1] for c in ci]) - y
        ax.errorbar(x, y, yerr=[lo, hi], color=col, marker=mk, ms=5, capsize=2, lw=2 if mode == "delayed" else 0,
                    elinewidth=1, label=f"{mode.capitalize()} (part-aware)")
        bx.plot(x, kv, color=col, marker=mk, ms=5, lw=2 if mode == "delayed" else 0, label=mode.capitalize())
    unif = [R[k] for k in ("uniform:0.5", "uniform:0.25") if k in R]
    if unif:
        ax.annotate("Uniform: " + ", ".join(f"{100 * u['dem']:+.0f}" for u in unif) + " pts\n(off scale; answer\nformat lost)",
                    xy=(0.38, -4.3), fontsize=7, color=INK2, ha="center")
        bx.plot([0.5, 0.25][:len(unif)], [u["pause_kv"] for u in unif], color=CAT[2], marker="^", ms=5, lw=0,
                label="Uniform")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(1.05, 0.05); ax.set_ylim(-5, 3)
    ax.set_xlabel("fraction of old tokens kept, $r$"); ax.set_ylabel("EM change vs keep (points)")
    ax.legend(fontsize=7, loc="upper right")
    bx.set_xlim(1.05, 0.05); bx.set_xlabel("fraction of old tokens kept, $r$")
    bx.set_ylabel("KV held during pause (tokens)"); bx.legend(fontsize=7)
    fig.tight_layout(); save(fig, out / "figs" / "exp1_quality.pdf")

    # figure: cache composition by message type at each pause (keep run)
    per = defaultdict(lambda: defaultdict(list))
    for r in base.values():
        for k, p in enumerate(r.get("pauses", [])):
            for t in TYPES:
                per[k][t].append(p["slots_by_type"].get(t, 0))
    ks = [k for k in sorted(per) if len(per[k]["system"]) >= 50][:6]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    bottom = np.zeros(len(ks))
    for t, col in zip(TYPES, CAT):
        v = np.array([np.mean(per[k][t]) for k in ks])
        ax.bar([k + 1 for k in ks], v, bottom=bottom, color=col, width=0.7, edgecolor="white", linewidth=1, label=t)
        bottom += v
    ax.set_xlabel("pause number (tool call)"); ax.set_ylabel("cached tokens (mean)")
    ax.legend(fontsize=7, loc="upper left"); fig.tight_layout()
    save(fig, out / "figs" / "kv_by_type.pdf")
    print("exp1: table + 2 figures")
    return rows


# ------------------------------------------------------------------ Exp2
def setting_name(w, link, M, seed):
    s = f"{w}, {'native' if link == 'native' else link.replace('link', '') + ' GB/s'}"
    return s + (f", M={M:g}" if M != 3 else "") + f", s{seed}"


def exp2(runs, out, prefix):
    rows = load_exp2(runs, prefix)
    if not rows:
        print(f"exp2: no runs with prefix {prefix}, skipped")
        return
    for r in rows:
        src(f"exp2 {r['policy']} {r['waits']} {r['link']} M{r['M']:g} s{r['seed']}", r["dir"])
    G = defaultdict(dict)
    for r in rows:
        G[(r["waits"], r["link"], r["M"], r["seed"])][r["policy"]] = r
    main = [k for k in G if k[2] == 3 and k[1] in ("native", "link4") and "offload" in G[k]]
    wo = {"short": 0, "medium": 1, "mixed": 2, "long": 3}
    main.sort(key=lambda k: (k[1] != "native", wo[k[0]], k[3]))

    # figure: paired latency difference vs offload, per setting
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(main) + 0.9))
    pols = [p for p in POLICIES if p != "offload"]
    for yi, k in enumerate(main):
        b = G[k]["offload"]
        for j, p in enumerate(pols):
            if p not in G[k]:
                continue
            r = G[k][p]
            ids = sorted(set(r["agents"]) & set(b["agents"]))
            m, lo, hi = paired_ci([r["agents"][i]["latency"] for i in ids], [b["agents"][i]["latency"] for i in ids])
            y = yi + (j - 2) * 0.13
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color=PCOL[p], marker=PMARK[p], ms=6 if p == "pausekv" else 4,
                        capsize=0, elinewidth=1.2, lw=0, label=None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(main)), [setting_name(*k) for k in main])
    ax.invert_yaxis()
    ax.set_xlabel("mean completion time minus Offload (s), per-agent paired 95% CI   (left = faster)")
    hs = [plt.Line2D([], [], color=PCOL[p], marker=PMARK[p], lw=0, ms=6 if p == "pausekv" else 4) for p in pols]
    ax.legend(hs, [PLABEL[p] for p in pols], ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18 - 0.6 / len(main)))
    fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_latency.pdf")

    # table: main results
    lines = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
             r"Setting & Policy & Tasks/min & Mean (s) & p95 (s) & Resume (ms) & Preempt. & Main actions \\", r"\midrule"]
    for k in main:
        first = True
        for p in POLICIES:
            if p not in G[k]:
                continue
            s = G[k][p]["s"]
            acts = sorted(s["actions"].items(), key=lambda kv: -kv[1])[:2]
            act = ", ".join(f"{a.replace('delayed:', 'comp. ')} {v}" for a, v in acts)
            lines.append(f"{setting_name(*k) if first else ''} & {PLABEL[p]} & {s['tasks_per_min']:.2f} & "
                         f"{s['latency_mean']:.1f} & {s['latency_p95']:.1f} & {1000 * s['resume_delay_mean']:.0f} & "
                         f"{s['preemptions']} & {act} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (out / "gen" / f"{prefix}_table.tex").write_text("\n".join(lines).replace("_", r"\_") + "\n")

    # figure: action map of PauseKV (share of pause decisions per action), every setting incl. sweeps
    pk = sorted([k for k in G if "pausekv" in G[k]], key=lambda k: (k[2], k[1] != "native", wo[k[0]], k[3]))
    if pk:
        kinds = ["keep", "offload", "recompute", "delayed:0.5", "delayed:0.25", "delayed:0.1"]
        # same colour as the fixed policy that always takes this action; compress ratios differ by hatch
        kcol = {"keep": PCOL["keep"], "offload": PCOL["offload"], "recompute": PCOL["recompute"],
                "delayed:0.5": PCOL["compress"], "delayed:0.25": PCOL["compress"], "delayed:0.1": PCOL["compress"]}
        khatch = {"delayed:0.5": "", "delayed:0.25": "////", "delayed:0.1": "xxxx"}
        fig, ax = plt.subplots(figsize=(6.6, 0.3 * len(pk) + 0.9))
        for yi, k in enumerate(pk):
            acts = defaultdict(int)
            for a, v in G[k]["pausekv"]["s"]["actions"].items():
                acts[a.split(":", 1)[1] if a.startswith("pressure:") else a] += v
            tot = sum(acts.values()); left = 0
            for a in kinds:
                w = acts.get(a, 0) / tot
                if w:
                    ax.barh(yi, w, left=left, color=kcol[a], edgecolor="white", linewidth=1, height=0.7,
                            hatch=khatch.get(a, ""))
                    if w > 0.08:
                        ax.text(left + w / 2, yi, f"{100 * w:.0f}%", ha="center", va="center", fontsize=6.5, color=INK)
                    left += w
        ax.set_yticks(range(len(pk)), [setting_name(*k) for k in pk]); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("share of PauseKV decisions (at pause or under memory pressure)")
        ax.grid(False)
        h, l = [], []
        for a in kinds:
            h.append(plt.Rectangle((0, 0), 1, 1, facecolor=kcol[a], edgecolor="white", hatch=khatch.get(a, "")))
            l.append(a.replace("delayed:", "compress r="))
        ax.legend(h, l, ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.5 / len(pk)))
        fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_action_map.pdf")

    # sweeps (only if present): link speed and memory budget, medium waits, seed 0
    for kind, keyf, xlab, fname in (
            ("link", lambda k: k[0] == "medium" and k[2] == 3 and k[3] == 0,
             "CPU-GPU link speed (GB/s, emulated; 'native' plotted at measured ~47)", "link_sweep"),
            ("M", lambda k: k[0] == "medium" and k[1] == "native" and k[3] == 0, "KV budget M (GB)", "budget_sweep")):
        ks = [k for k in G if keyf(k)]
        xv = (lambda k: 47.0 if k[1] == "native" else float(k[1][4:])) if kind == "link" else (lambda k: k[2])
        if len({xv(k) for k in ks}) < 3:
            print(f"exp2: {fname} needs >= 3 settings, have {sorted({xv(k) for k in ks})}; skipped")
            continue
        fig, ax = plt.subplots(figsize=(3.3, 2.5))
        for p in POLICIES:
            pts = sorted((xv(k), G[k][p]["s"]["latency_mean"]) for k in ks if p in G[k])
            if len(pts) >= 2:
                ax.plot(*zip(*pts), color=PCOL[p], marker=PMARK[p], ms=5, label=PLABEL[p])
        if kind == "link":
            ax.set_xscale("log")
        ax.set_xlabel(xlab, fontsize=7.5); ax.set_ylabel("mean completion time (s)"); ax.legend(fontsize=7)
        fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_{fname}.pdf")
    print(f"exp2 ({prefix}): {len(rows)} runs, {len(main)} main settings")


# ------------------------------------------------------------------ offload pinning lesson (day 2 vs day 3)
def offload_cost(runs, out):
    lines = []
    for prefix in ("exp2", "exp2p"):
        secs, gb = [], []
        for d in sorted(Path(runs).glob(f"*_{prefix}_offload_medium_native_s0")):
            for l in open(d / "events.jsonl", encoding="utf-8"):
                e = json.loads(l)
                if e["ev"] == "action" and e["action"] == "offload":
                    secs.append(e["secs"]); gb.append(e["freed_gb"])
            src(f"offload cost {prefix}", d.name)
        if secs:
            s, g = np.array(secs), np.array(gb) * 2**30 / 1e9
            lines.append(f"{prefix}: n={len(s)} mean {1000 * s.mean():.1f} ms, median {1000 * np.median(s):.1f} ms, "
                         f"max {1000 * s.max():.0f} ms, effective {g.sum() / s.sum():.1f} GB/s, total {s.sum():.1f} s")
    if lines:
        (out / "gen" / "offload_cost.txt").write_text("\n".join(lines) + "\n")
        print("offload cost:", *lines, sep="\n  ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "report"))
    ap.add_argument("--exp2_prefix", default="exp2")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    (out / "gen").mkdir(parents=True, exist_ok=True)
    exp1(a.runs, out)
    exp2(a.runs, out, a.exp2_prefix)
    # fixed names the report includes, so switching day 2 -> day 3 data needs no LaTeX edit
    import shutil
    for f in list((out / "figs").glob(f"{a.exp2_prefix}_*.pdf")) + list((out / "gen").glob(f"{a.exp2_prefix}_*.tex")):
        shutil.copyfile(f, f.with_name("main" + f.name[len(a.exp2_prefix):]))
    (out / "gen" / "main_prefix.tex").write_text(
        r"\newcommand{\ExpTwoData}{" + ("day 3, pinned pool" if a.exp2_prefix == "exp2p" else
                                         "day 2, PRELIMINARY: per-offload pinning") + "}\n")
    offload_cost(a.runs, out)
    (out / "gen" / "sources.txt").write_text("\n".join(SOURCES) + "\n")


if __name__ == "__main__":
    main()
