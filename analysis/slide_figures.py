"""Figures for the presentation (simple diagrams + charts from the run data).

    .venv/Scripts/python analysis/slide_figures.py          -> report/slides/figs/*.pdf (+ png/ previews)
Numbers come from the run folders via analysis/exp2_table.py and analysis/paired.py, never typed in by hand
(except the diagram labels).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.exp2_table import latest_clean, load as load_exp2  # noqa: E402
from analysis.paired import load as load_exp1  # noqa: E402

OUT = ROOT / "report" / "slides" / "figs"
# one colour per action, everywhere (reference categorical palette, fixed order)
C = {"keep": "#2a78d6", "offload": "#1baf7a", "recompute": "#eda100", "compress": "#e87ba4", "pausekv": "#008300"}
INK, INK2, LINE, SOFT = "#1d1d1b", "#5f5e5a", "#c9c8c2", "#f3f2ee"
THEME = "#3333b3"  # beamer Madrid blue

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / "png" / f"{name}.png", dpi=150)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec=INK2, tc=INK, fs=8.5, bold=False, lw=1.0, r=0.04):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=1.2, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- 1. an agent's life: work, wait, work
def fig_timeline():
    fig, ax = canvas(4.7, 1.6)
    segs = [("think", 0.25), ("wait", 1.0), ("think", 0.35), ("wait", 0.8), ("think", 0.3), ("wait", 0.9),
            ("think", 0.3)]
    x0, y = 0.85, 0.95
    x = x0
    for name, w in segs:
        gpu = name == "think"
        ax.add_patch(Rectangle((x, y), w, 0.28, fc=THEME if gpu else "white", ec=THEME, lw=1))
        if not gpu:
            ax.text(x + w / 2, y + 0.14, "waiting", ha="center", va="center", fontsize=6.8, color=THEME)
        x += w
    ax.text(x0 - 0.08, y + 0.14, "Agent", ha="right", va="center", fontsize=8, color=INK)
    xs, ys, x, level = [x0], [0.0], x0, 0.1
    for name, w in segs:
        xs += [x, x + w]; ys += [level, level]
        if name == "wait":
            level += 0.1
        x += w
    base = 0.3
    ax.fill_between(xs, base, [base + v for v in ys], color="#e34948", alpha=0.16, lw=0)
    ax.plot(xs, [base + v for v in ys], color="#e34948", lw=1.4)
    ax.text(x0 - 0.08, base + 0.18, "GPU memory\nheld", ha="right", va="center", fontsize=7.2, color="#b23a39")
    # legend
    ax.add_patch(Rectangle((x0, 1.38), 0.16, 0.12, fc=THEME, ec=THEME))
    ax.text(x0 + 0.22, 1.44, "GPU is working for this agent", fontsize=6.8, va="center", color=INK2)
    ax.add_patch(Rectangle((x0 + 2.05, 1.38), 0.16, 0.12, fc="white", ec=THEME))
    ax.text(x0 + 2.27, 1.44, "GPU has nothing to do for it", fontsize=6.8, va="center", color=INK2)
    ax.text(x0 + 2.2, 0.08, "...but its memory stays blocked the whole time", fontsize=7, color="#b23a39",
            ha="center")
    save(fig, "timeline")


# ---------------------------------------------------------------- 2. the four options
def fig_four_options():
    fig, ax = canvas(4.9, 2.2)
    gx, gw = 1.05, 1.1        # GPU bar column
    cx, cw = 4.0, 0.8         # CPU column
    ax.text(gx + gw / 2, 2.02, "GPU memory", ha="center", fontsize=7.5, color=INK2, fontweight="bold")
    ax.text(cx + cw / 2, 2.02, "CPU memory", ha="center", fontsize=7.5, color=INK2, fontweight="bold")
    rows = [("Keep", "keep", 1.0, "stays on the GPU"),
            ("Offload", "offload", 0.0, "moved to CPU,\ncopied back later"),
            ("Recompute", "recompute", 0.0, "deleted now,\nrebuilt later"),
            ("Compress", "compress", 0.3, "a smaller copy\nstays on the GPU")]
    for i, (lab, k, frac, note) in enumerate(rows):
        y = 1.6 - i * 0.43
        ax.text(0.05, y + 0.12, lab, fontsize=8.5, color=C[k], fontweight="bold", va="center")
        ax.add_patch(Rectangle((gx, y), gw, 0.24, fc="white", ec=LINE, lw=0.8))
        if frac > 0:
            ax.add_patch(Rectangle((gx, y), gw * frac, 0.24, fc=C[k], ec="none"))
        ax.text(2.3, y + 0.12, note, fontsize=6.8, color=INK2, va="center", linespacing=1.15)
        if k == "offload":
            ax.add_patch(Rectangle((cx, y), cw, 0.24, fc=C[k], ec="none"))
            arrow(ax, 3.35, y + 0.12, cx - 0.04, y + 0.12, color=C[k], lw=1.3)
        else:
            ax.add_patch(Rectangle((cx, y), cw, 0.24, fc="white", ec=LINE, lw=0.8))
    ax.text(0.05, 0.02, "Bar = one agent's KV cache (about 1.5 GB for a 10,000-token conversation)", fontsize=6.6,
            color=INK2)
    save(fig, "four_options")


# ---------------------------------------------------------------- 3. compression: which tokens are touched
def fig_compression():
    fig, ax = canvas(4.7, 1.5)
    parts = [("system\nprompt", 0.55, "#7a7a74", 1.0), ("user\nquestion", 0.5, "#7a7a74", 1.0),
             ("search 1\nresults", 0.95, C["compress"], 0.25), ("search 2\nresults", 0.95, C["compress"], 0.25),
             ("latest\nsearch", 0.95, "#7a7a74", 1.0)]
    x, y = 0.1, 0.6
    spans = []
    for name, w, col, keep in parts:
        ax.add_patch(Rectangle((x, y), w, 0.34, fc="white", ec=col, lw=1))
        if keep < 1:
            rng = np.random.default_rng(int(w * 100 + x * 10))
            for t in np.sort(rng.choice(np.linspace(x + 0.03, x + w - 0.05, 36), int(36 * keep), replace=False)):
                ax.add_patch(Rectangle((t, y + 0.03), 0.022, 0.28, fc=col, ec="none"))
        else:
            ax.add_patch(Rectangle((x, y), w, 0.34, fc=col, ec="none", alpha=0.85))
        ax.text(x + w / 2, y - 0.2, name, ha="center", va="center", fontsize=6.8, color=INK2)
        spans.append((x, x + w))
        x += w + 0.04
    def bracket(x0, x1, text, col):
        ax.plot([x0, x0, x1, x1], [1.02, 1.08, 1.08, 1.02], color=col, lw=0.9)
        ax.text((x0 + x1) / 2, 1.14, text, ha="center", va="bottom", fontsize=6.9, color=col)
    bracket(spans[0][0], spans[1][1], "never touched", "#55554f")
    bracket(spans[2][0], spans[3][1], "older results: keep only the 25%\nthe model looks at most", "#b2507a")
    bracket(spans[4][0], spans[4][1], "never touched", "#55554f")
    save(fig, "compression")


# ---------------------------------------------------------------- 4. PauseKV flow (the product)
def fig_flow():
    fig, ax = canvas(5.1, 2.45)
    box(ax, 0.05, 1.85, 1.2, 0.45, "Agent calls\na tool", fc="white", ec=THEME, tc=THEME, fs=8)
    box(ax, 1.6, 1.75, 1.35, 0.65, "PauseKV\ndecides", fc=THEME, ec=THEME, tc="white", fs=9.5, bold=True)
    arrow(ax, 1.25, 2.07, 1.58, 2.07)
    ins = [("Cost of each action\n(measured on this GPU)", 1.95), ("Accuracy cost\n(measured for this model)", 1.3),
           ("Free memory\nright now", 0.65)]
    for t, y in ins:
        box(ax, 3.4, y, 1.65, 0.5, t, fc=SOFT, ec=LINE, fs=6.8)
        arrow(ax, 3.38, y + 0.25, 2.97, 2.07, color=LINE, lw=1)
    acts = [("Keep", "keep"), ("Offload", "offload"), ("Recompute", "recompute"), ("Compress", "compress")]
    for i, (t, k) in enumerate(acts):
        x = 0.05 + i * 0.82
        box(ax, x, 0.72, 0.78, 0.36, t, fc="white", ec=C[k], tc=C[k], fs=6.4, bold=True)
        arrow(ax, 2.27, 1.73, x + 0.39, 1.1, color=C[k], lw=1)
        arrow(ax, x + 0.39, 0.7, x + 0.39, 0.48, color=LINE, lw=0.9)
    box(ax, 0.05, 0.08, 3.23, 0.38, "Tool returns → cache back (or rebuilt) → agent continues",
        fc="white", ec=LINE, fs=6.0)
    save(fig, "flow")


# ---------------------------------------------------------------- 5. accuracy cost (Exp 1)
def fig_accuracy():
    runs = ROOT / "runs"
    def run(model, action):
        ds = sorted(d for d in runs.glob(f"*_exp1_{model}_{action}") if (d / "results.jsonl").exists()
                    and sum(1 for _ in open(d / "results.jsonl")) >= 400)
        return load_exp1(ds[-1]) if ds else None
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.7, 1.95), gridspec_kw={"width_ratios": [1.25, 1]})
    # left: cache held during a pause, 8B
    acts = [("keep", "Keep\nall"), ("delayed-0.5", "50%"), ("delayed-0.25", "25%"), ("delayed-0.1", "10%")]
    vals = []
    for a, _ in acts:
        R = run("Qwen3-8B", a)
        vals.append(np.mean([r["pause_kv"] for r in R.values() if "error" not in r]))
    cols = [C["keep"]] + [C["compress"]] * 3
    ax.bar(range(4), vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 60, f"{v:,.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(4), [l for _, l in acts], fontsize=7)
    ax.set_xlabel("old tokens kept", fontsize=7.5)
    ax.set_ylabel("tokens held while waiting", fontsize=7.5)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("Memory held in a pause (8B)", fontsize=8, color=INK)
    # right: EM change vs keep, 8B and 4B
    ks = [("delayed-0.5", "50%"), ("delayed-0.25", "25%"), ("delayed-0.1", "10%")]
    for j, (model, col, lab) in enumerate((("Qwen3-8B", C["pausekv"], "8B"), ("Qwen3-4B", C["recompute"], "4B"))):
        base = run(model, "keep")
        d = []
        for a, _ in ks:
            R = run(model, a)
            ids = [i for i in R if i in base]
            d.append(100 * np.mean([R[i]["em"] - base[i]["em"] for i in ids]))
        bx.bar(np.arange(3) + (j - 0.5) * 0.34, d, width=0.32, color=col, label=lab)
        for i, v in enumerate(d):
            bx.text(i + (j - 0.5) * 0.34, v + (0.12 if v >= 0 else -0.12), f"{v:+.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=6, color=INK)
    bx.axhline(0, color=INK2, lw=0.8)
    bx.set_xticks(range(3), [l for _, l in ks], fontsize=7)
    bx.set_xlabel("old tokens kept", fontsize=7.5)
    bx.set_ylabel("accuracy change (points)", fontsize=7.5)
    bx.set_ylim(-3.8, 2.3)
    bx.legend(fontsize=7, loc="upper right", ncol=2, handlelength=1.0, columnspacing=0.8)
    bx.set_title("Accuracy cost", fontsize=8, color=INK)
    fig.tight_layout(w_pad=1.2)
    save(fig, "accuracy")


# ---------------------------------------------------------------- 6. headline vs the default + link sweep
def exp2_data():
    rows, _ = latest_clean(load_exp2(str(ROOT / "runs"), "exp2p"))
    G = defaultdict(dict)
    for r in rows:
        G[(r["waits"], r["link"], r["M"], r["seed"])][r["policy"]] = r
    return rows, G


def fig_headline(rows):
    sel = lambda p: [r for r in rows if r["policy"] == p and r["waits"] == "medium" and r["link"] == "native"  # noqa
                     and r["M"] == 3]
    pols = [("keep", "Default\n(keep + rebuild)"), ("offload", "Always\noffload"), ("pausekv", "PauseKV")]
    tpm = [np.mean([r["s"]["tasks_per_min"] for r in sel(p)]) for p, _ in pols]
    lat = [np.mean([r["s"]["latency_mean"] for r in sel(p)]) for p, _ in pols]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.7, 1.85))
    for a, v, t, fmt in ((ax, tpm, "Tasks finished per minute (higher is better)", "{:.1f}"),
                         (bx, lat, "Average time per task, s (lower is better)", "{:.0f}")):
        a.bar(range(3), v, color=[C[p] for p, _ in pols], width=0.6)
        for i, x in enumerate(v):
            a.text(i, x * 1.02, fmt.format(x), ha="center", va="bottom", fontsize=7.5, color=INK)
        a.set_xticks(range(3), [l for _, l in pols], fontsize=6.6)
        a.set_title(t, fontsize=7.2, color=INK)
        a.set_ylim(0, max(v) * 1.2)
        a.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, "headline")
    return dict(zip([p for p, _ in pols], zip(tpm, lat)))


def fig_links(G):
    D = defaultdict(lambda: defaultdict(list))
    for (w, l, M, s), g in G.items():
        if w == "medium" and M == 3 and "offload" in g:
            for p in ("compress", "pausekv"):
                if p in g:
                    D[l][p].append(g[p]["s"]["latency_mean"] - g["offload"]["s"]["latency_mean"])
    order = ["link1", "link2", "link4", "link8", "link16", "native"]
    labels = ["1", "2", "4", "8", "16", "50\n(real)"]
    fig, ax = plt.subplots(figsize=(4.7, 2.0))
    x = np.arange(len(order))
    for p, lab in (("compress", "Always compress"), ("pausekv", "PauseKV")):
        y = [-np.mean(D[l][p]) for l in order]  # time SAVED vs always-offload
        ax.plot(x, y, color=C[p], marker="o" if p == "compress" else "*", ms=5 if p == "compress" else 8, lw=1.8,
                label=lab)
    ax.axhline(0, color=C["offload"], lw=1.5, ls="--")
    ax.text(4.0, -6, "Always offload (= 0)", fontsize=6.8, color=C["offload"], ha="center", va="top")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_xlabel("CPU-GPU link speed (GB/s)", fontsize=7.5)
    ax.set_ylabel("seconds saved per task\nvs always offload", fontsize=7.2)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(axis="y", labelsize=6.5)
    save(fig, "links")
    return {l: {p: float(np.mean(v)) for p, v in D[l].items()} for l in order}


def main():
    fig_timeline(); fig_four_options(); fig_compression(); fig_flow(); fig_accuracy()
    rows, G = exp2_data()
    h = fig_headline(rows)
    links = fig_links(G)
    print("headline (tasks/min, mean s):", {k: (round(a, 2), round(b, 1)) for k, (a, b) in h.items()})
    print("time vs offload (s, negative = faster):", {k: {p: round(x, 1) for p, x in v.items()} for k, v in links.items()})


if __name__ == "__main__":
    main()
