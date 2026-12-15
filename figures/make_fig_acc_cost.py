"""P4 summary figure: accuracy against input tokens per question for each design, local models pooled,
at 64 and 128 welds. Usage: python make_fig_acc_cost.py <acc_cost.csv> <out_dir>
acc_cost.csv columns: design, N, k (correct), n (questions), tok (median input tokens per question)."""
import sys, os, math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
# validated categorical slots (dataviz palette, light); identity also carried by marker and a direct label
STY = {"A1M2": dict(c="#2a78d6", m="o", lab="one agent"),
       "A3M2": dict(c="#eb6834", m="^", lab="team by expert"),
       "A3LM2R": dict(c="#6250d6", m="s", lab="team by line"),
       "A3BM2R": dict(c="#e87ba4", m="D", lab="team by batch"),
       "A1M2D": dict(c="#1baf7a", m="P", lab="code decides\n(reference)")}
# label offsets in points (dx, dy, ha) per panel, set after looking at the render
OFF = {64: {"A1M2": (7, -3, "left"), "A3M2": (7, -3, "left"), "A3LM2R": (-7, 5, "right"),
            "A3BM2R": (7, -9, "left"), "A1M2D": (8, -4, "left")},
       128: {"A1M2": (7, -3, "left"), "A3LM2R": (-7, 5, "right"), "A3BM2R": (7, -4, "left"),
             "A1M2D": (-8, -4, "right")}}


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


d = pd.read_csv(src)
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
for ax, N in zip(axes, (64, 128)):
    s = d[(d.N == N) & d.design.isin(STY)]
    for r in s.itertuples():
        st = STY[r.design]; acc = 100 * r.k / r.n; lo, hi = wilson(r.k, r.n); x = r.tok / 1000
        ax.plot([x, x], [lo, hi], color=st["c"], lw=1.1, solid_capstyle="round", zorder=2)
        ax.plot(x, acc, marker=st["m"], ms=7, color=st["c"], mec="white", mew=1.0, zorder=3, ls="none")
        dx, dy, ha = OFF[N][r.design]
        ax.annotate(f"{st['lab']}\n{r.k}/{r.n}", (x, acc), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.6, color=INK, linespacing=1.05)
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(["10k", "20k", "50k", "100k", "200k"])
    ax.minorticks_off(); ax.set_xlim(8, 260); ax.set_ylim(0, 105)
    ax.set_title(f"({'a' if N == 64 else 'b'}) {N} welds per question", fontsize=8.3, fontweight="bold")
    ax.set_xlabel("median input tokens per question (log scale)")
    ax.grid(axis="both", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("questions correct (%), 95% interval")
axes[1].text(0.98, 0.04, "team by expert not run at 128 welds", transform=axes[1].transAxes, ha="right",
             fontsize=7.4, color=MUTED)
fig.tight_layout()
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_acc_cost.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out, "fig_acc_cost.png"), dpi=300, bbox_inches="tight")
