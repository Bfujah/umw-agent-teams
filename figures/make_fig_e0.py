"""Figure 2 of the P4 draft: tool-key accuracy by batch size, one panel per model.
Usage: python make_fig_e0.py <p4_questions.csv> <out_dir>
Reads the per-question file written by analyze_p4.py. A model with no runs yet gets an empty panel."""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

csv = sys.argv[1] if len(sys.argv) > 1 else "p4_questions.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

d = pd.read_csv(csv)
MODELS = [("qwen3.5-4b@long", "Qwen3.5-4B"), ("qwen3.5-35b-a3b@long", "Qwen3.5-35B-A3B"), ("gpt-oss-120b@long", "gpt-oss-120b")]
COL = {"M1": "#eb6834", "M2": "#2a78d6"}          # validated pair (dataviz palette), same as P3
CELLS = {"A1M1": dict(color=COL["M1"], ls="-", marker="o"),
         "A3M1": dict(color=COL["M1"], ls="--", marker="o", mfc="white"),
         "A1M2": dict(color=COL["M2"], ls="-", marker="s"),
         "A3M2": dict(color=COL["M2"], ls="--", marker="s", mfc="white")}
LAB = {"A1M1": "one agent, in context (A1M1)", "A3M1": "coordinator + experts, in context (A3M1)",
       "A1M2": "one agent, shared board (A1M2)", "A3M2": "coordinator + experts, shared board (A3M2)"}
Ns = [16, 32, 64]
JIT = {"A1M1": 0.95, "A3M1": 0.983, "A1M2": 1.017, "A3M2": 1.052}   # small offsets so equal points stay visible

fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True)
for ax, letter, (m, lab) in zip(axes, "abc", MODELS):
    s = d[d.model == m]
    if s.empty:
        ax.text(0.5, 0.5, "runs in progress", transform=ax.transAxes, ha="center", va="center", color="#52514e")
    for c, sty in CELLS.items():
        x = s[s.cell == c].groupby("N").correct.mean().mul(100).reindex(Ns)
        if x.notna().any():
            ax.plot([n * JIT[c] for n in Ns], x.values, lw=1.5, ms=4.5, mec=sty["color"], mew=1.1, label=LAB[c], **sty)
    ax.set_xscale("log", base=2); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
    ax.minorticks_off(); ax.set_xlim(13, 78); ax.set_ylim(-3, 105)
    ax.set_title(f"({letter}) {lab}", fontsize=8.3, fontweight="bold")
    ax.set_xlabel("welds per question (N)")
    ax.grid(axis="y", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("correct vs tool key (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.17, 1, 1))
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig2_e0_accuracy.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out, "fig2_e0_accuracy.png"), dpi=300, bbox_inches="tight")
