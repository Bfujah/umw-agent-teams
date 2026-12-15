"""Figure for E2: accuracy by batch size for one agent with the board (A1M2), with code flags (A1M2F)
and with code-decided welds (A1M2D), one panel per local model.
Usage: python make_fig_e2.py <p4_e2_questions.csv> <out_dir>"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

csv = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
d = pd.read_csv(csv)
MODELS = [("qwen3.5-4b@long", "Qwen3.5-4B"), ("qwen3.5-35b-a3b@long", "Qwen3.5-35B-A3B"), ("gpt-oss-120b@long", "gpt-oss-120b")]
# validated categorical slots (dataviz palette); markers and line styles carry identity too
STY = {"A1M2": dict(color="#2a78d6", ls="-", marker="s"),
       "A1M2F": dict(color="#eda100", ls=":", marker="^", mfc="white"),
       "A1M2D": dict(color="#1baf7a", ls="-", marker="o")}
LAB = {"A1M2": "one agent, board (A1M2)", "A1M2F": "+ escalation flags by code (A1M2F)",
       "A1M2D": "+ code decides each weld (A1M2D)"}
JIT = {"A1M2": 0.97, "A1M2F": 1.0, "A1M2D": 1.03}
Ns = [16, 32, 64, 128]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True)
for ax, letter, (m, lab) in zip(axes, "abc", MODELS):
    s = d[d.model == m]
    for des, sty in STY.items():
        x = s[s.design == des].groupby("N").correct.mean().mul(100).reindex(Ns)
        ax.plot([n * JIT[des] for n in Ns], x.values, lw=1.5, ms=4.5, mec=sty["color"], mew=1.1, label=LAB[des], **sty)
    ax.set_xscale("log", base=2); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
    ax.minorticks_off(); ax.set_xlim(13, 155); ax.set_ylim(-3, 105)
    ax.set_title(f"({letter}) {lab}", fontsize=8.3, fontweight="bold"); ax.set_xlabel("welds per question (N)")
    ax.grid(axis="y", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("correct vs tool key (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.12, 1, 1))
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig4_e2_accuracy.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out, "fig4_e2_accuracy.png"), dpi=300, bbox_inches="tight")
