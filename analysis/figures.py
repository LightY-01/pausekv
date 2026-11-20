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
from analysis.exp2_table import latest_clean, load as load_exp2  # noqa: E402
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
WORDER = {"short": 0, "medium": 1, "mixed": 2, "long": 3}


def link_gbps(link):
    return 47.0 if link == "native" else float(link[4:])  # native: measured ~47 GB/s reload


def setting_name(w, link, M):
    s = f"{w}, {'native link' if link == 'native' else link[4:] + ' GB/s'}"
    return s + (f", M={M:g} GB" if M != 3 else "")


def exp2(runs, out, prefix):
    rows, dropped = latest_clean(load_exp2(runs, prefix))
    if not rows:
        print(f"exp2: no runs with prefix {prefix}, skipped")
        return
    for r in rows:
        src(f"exp2 {r['policy']} {r['waits']} {r['link']} M{r['M']:g} s{r['seed']}", r["dir"])
    for d in dropped:
        src("exp2 LEFT OUT (another job on the GPU, no clean re-run)", d)
    G = defaultdict(dict)  # (waits, link, M, seed) -> policy -> row
    for r in rows:
        G[(r["waits"], r["link"], r["M"], r["seed"])][r["policy"]] = r
    # per setting (waits, link, M): policy -> list of (seed, latency minus offload, row)
    D = defaultdict(lambda: defaultdict(list))
    for (w, l, M, seed), g in G.items():
        if "offload" not in g:
            continue
        for p, r in g.items():
            D[(w, l, M)][p].append((seed, r["s"]["latency_mean"] - g["offload"]["s"]["latency_mean"], r))
    nseed = {k: len(v["offload"]) for k, v in D.items()}

    # ---- main figure: M=3, native and 4 GB/s, every waits setting; mean over seeds + each seed
    main = sorted([k for k in D if k[2] == 3 and k[1] in ("native", "link4")],
                  key=lambda k: (k[1] != "native", WORDER[k[0]]))
    pols = [p for p in POLICIES if p != "offload"]
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(main) + 1.0))
    for yi, k in enumerate(main):
        for j, p in enumerate(pols):
            v = [d for _, d, _ in D[k].get(p, [])]
            if not v:
                continue
            y = yi + (j - 2) * 0.14
            ax.scatter(v, [y] * len(v), s=9, color=PCOL[p], alpha=0.45, linewidths=0)
            ax.plot([min(v), max(v)], [y, y], color=PCOL[p], lw=1, alpha=0.6)
            ax.scatter([np.mean(v)], [y], s=45 if p == "pausekv" else 22, color=PCOL[p], marker=PMARK[p], zorder=3,
                       edgecolors="white", linewidths=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(main)),
                  [f"{setting_name(*k)}  ({nseed[k]} seed{'s' if nseed[k] > 1 else ''})" for k in main])
    ax.invert_yaxis()
    ax.set_xlabel("mean completion time minus Offload (s)   (left = faster; large mark = mean over seeds, dots = seeds)")
    hs = [plt.Line2D([], [], color=PCOL[p], marker=PMARK[p], lw=0, ms=7 if p == "pausekv" else 5) for p in pols]
    ax.legend(hs, [PLABEL[p] for p in pols], ncol=5, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.12 - 0.5 / len(main)))
    fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_latency.pdf")

    # ---- main table: per setting and policy, mean over seeds
    def share(rs):
        acts = defaultdict(int)
        for r in rs:
            for a, v in r["s"]["actions"].items():
                if a.startswith(("pressure:", "preempt:", "ttl_expired:")):
                    a = a.split(":", 1)[1]
                acts[a] += v
        tot = sum(acts.values())
        top = sorted(acts.items(), key=lambda kv: -kv[1])[:2]
        return ", ".join(f"{a.replace('delayed:', 'comp. ')} {100 * v / tot:.0f}%" for a, v in top)

    lines = [r"\begin{tabular}{llrrrrrrl}", r"\toprule",
             r"Setting & Policy & Seeds & Tasks/min & Mean (s) & vs Offload (s) [min, max] & Resume (ms) & Preempt. "
             r"& Actions \\", r"\midrule"]
    for k in main:
        first = True
        for p in POLICIES:
            L = D[k].get(p)
            if not L:
                continue
            rs = [r for _, _, r in L]
            dv = [d for _, d, _ in L]

            def m(f):
                return np.mean([f(r["s"]) for r in rs])
            if p == "offload":
                dl = "--"
            elif len(dv) > 1:
                dl = f"{np.mean(dv):+.1f} [{min(dv):+.1f}, {max(dv):+.1f}]"
            else:
                dl = f"{dv[0]:+.1f}"
            lines.append(f"{setting_name(*k) if first else ''} & {PLABEL[p]} & {len(rs)} & "
                         f"{m(lambda s: s['tasks_per_min']):.2f} & {m(lambda s: s['latency_mean']):.1f} & {dl} & "
                         f"{m(lambda s: 1000 * s['resume_delay_mean']):.0f} & {m(lambda s: s['preemptions']):.0f} & "
                         f"{share(rs)} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    txt = "\n".join(lines).replace("_", r"\_").replace("%", r"\%")
    (out / "gen" / f"{prefix}_table.tex").write_text(txt + "\n")

    # ---- action map: what PauseKV chose, every setting, summed over seeds
    pk = sorted([k for k in D if "pausekv" in D[k]], key=lambda k: (k[2], -link_gbps(k[1]), WORDER[k[0]]))
    kinds = ["keep", "offload", "recompute", "delayed:0.5", "delayed:0.25", "delayed:0.1"]
    kcol = {"keep": PCOL["keep"], "offload": PCOL["offload"], "recompute": PCOL["recompute"],
            "delayed:0.5": PCOL["compress"], "delayed:0.25": PCOL["compress"], "delayed:0.1": PCOL["compress"]}
    khatch = {"delayed:0.5": "", "delayed:0.25": "////", "delayed:0.1": "xxxx"}
    fig, ax = plt.subplots(figsize=(6.6, 0.3 * len(pk) + 0.9))
    for yi, k in enumerate(pk):
        acts = defaultdict(int)
        for _, _, r in D[k]["pausekv"]:
            for a, v in r["s"]["actions"].items():
                acts[a.split(":", 1)[1] if a.startswith("pressure:") else a] += v
        tot = sum(acts.values())
        left = 0
        for a in kinds:
            w = acts.get(a, 0) / tot
            if w:
                ax.barh(yi, w, left=left, color=kcol[a], edgecolor="white", linewidth=1, height=0.7,
                        hatch=khatch.get(a, ""))
                if w > 0.08:
                    ax.text(left + w / 2, yi, f"{100 * w:.0f}%", ha="center", va="center", fontsize=6.5, color=INK)
                left += w
    ax.set_yticks(range(len(pk)), [setting_name(*k) for k in pk])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of PauseKV decisions (at pause or under memory pressure), all seeds")
    ax.grid(False)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=kcol[a], edgecolor="white", hatch=khatch.get(a, "")) for a in kinds]
    ax.legend(h, [a.replace("delayed:", "compress r=") for a in kinds], ncol=6, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.12 - 0.5 / len(pk)))
    fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_action_map.pdf")

    # ---- sweeps (medium waits): x = link speed (M=3) or budget (native link); y = latency minus offload
    sweeps = (("link_sweep", lambda k: k[0] == "medium" and k[2] == 3, lambda k: link_gbps(k[1]),
               "CPU-GPU link speed (GB/s; 1-16 emulated, 47 = real link)", True),
              ("budget_sweep", lambda k: k[0] == "medium" and k[1] == "native", lambda k: k[2],
               "KV memory budget M (GB)", False))
    for fname, sel, xf, xlab, logx in sweeps:
        ks = sorted([k for k in D if sel(k)], key=xf)
        if len(ks) < 3:
            print(f"exp2: {fname}: only {len(ks)} settings, skipped")
            continue
        fig, ax = plt.subplots(figsize=(3.3, 2.6))
        for p in pols:
            pts = [(xf(k), np.mean([d for _, d, _ in D[k][p]]), min(d for _, d, _ in D[k][p]),
                    max(d for _, d, _ in D[k][p])) for k in ks if p in D[k]]
            if len(pts) < 2:
                continue
            x, y, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=PCOL[p], marker=PMARK[p], ms=6 if p == "pausekv" else 4,
                        capsize=0, elinewidth=0.8, lw=1.5, label=PLABEL[p])
        ax.axhline(0, color=INK2, lw=0.8)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 4, 8, 16, 47], ["1", "2", "4", "8", "16", "47"])
        ax.set_xlabel(xlab, fontsize=7.5)
        ax.set_ylabel("completion time minus Offload (s)", fontsize=8)
        ax.legend(fontsize=6.5)
        fig.tight_layout(); save(fig, out / "figs" / f"{prefix}_{fname}.pdf")

    # numbers the report text quotes
    with open(out / "gen" / f"{prefix}_numbers.txt", "w") as f:
        for k in sorted(D, key=lambda k: (k[2], -link_gbps(k[1]), WORDER[k[0]])):
            for p in POLICIES:
                if p in D[k]:
                    v = [d for _, d, _ in D[k][p]]
                    rs = [r for _, _, r in D[k][p]]
                    f.write(f"{setting_name(*k):30s} {p:10s} n={len(v)} vs_offload mean {np.mean(v):+6.1f} "
                            f"min {min(v):+6.1f} max {max(v):+6.1f} | lat {np.mean([r['s']['latency_mean'] for r in rs]):6.1f}"
                            f" tpm {np.mean([r['s']['tasks_per_min'] for r in rs]):5.2f} seeds {sorted(s for s, _, _ in D[k][p])}\n")
        f.write("left out (disturbed, no clean re-run): " + ", ".join(dropped) + "\n")
    print(f"exp2 ({prefix}): {len(rows)} clean runs, {len(dropped)} left out, {len(main)} main settings")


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
