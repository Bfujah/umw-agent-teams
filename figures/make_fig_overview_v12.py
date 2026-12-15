"""P4 Figure 1 (v12): high-level study overview in three blocks, print-size text (8 to 9 pt).
Usage: python make_fig_overview_v12.py <out_dir>"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

out = sys.argv[1] if len(sys.argv) > 1 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans", "pdf.fonttype": 42})
INK, MUTED, EDGE = "#0b0b0b", "#52514e", "#9a9993"
PLANT, AGENT, GRADE = "#eaf1fb", "#fbeee6", "#e8f4ec"

fig = plt.figure(figsize=(7.1, 3.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 46.5); ax.axis("off")


def block(x, w, col, num, title, items):
    ax.add_patch(FancyBboxPatch((x, 1.2), w, 41.5, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=EDGE, lw=0.8))
    ax.text(x + 1.4, 45.2, f"{num}  {title}", fontsize=9.5, fontweight="bold", color=INK, va="center")
    y = 40.0
    for head, body in items:
        ax.text(x + 1.4, y, head, fontsize=8.6, fontweight="bold", color=INK, va="top")
        y -= 3.1
        for line in body:
            ax.text(x + 1.4, y, line, fontsize=8.0, color=INK, va="top")
            y -= 2.8
        y -= 1.6


block(1, 30.5, PLANT, "1", "Plant (UMW, real data)", [
    ("Four lines, 1,503 welds", ["L1 horn/anvil wear, L2 Cu-Cu DOE,", "L3 multi-material, L4 tool/surface"]),
    ("Validated experts per line", ["strength, condition and", "unknown-fault models"]),
    ("Domain expert", ["is each model valid for", "each weld?"]),
    ("Hidden from all agents", ["measured strength,", "true tool and surface state"])])
block(34.5, 31.5, AGENT, "2", "Agent designs (generic)", [
    ("Work division", ["one agent, or a team split", "by expert, by line or by batch"]),
    ("Shared memory", ["results in the conversation", "or on a board written by code"]),
    ("Verification", ["a coverage critic in code"]),
    ("Reference", ["code decides each item;", "one agent answers questions"])])
block(69, 30, GRADE, "3", "Questions and grading", [
    ("Questions (16 to 128 welds)", ["plan, counts, root cause,", "maintenance, under a decision rule"]),
    ("Tool key (primary)", ["decision rule applied in code to the", "expert outputs; exact match"]),
    ("Trace replay", ["which values reached the agent;", "where each error arose"]),
    ("Physical key", ["the same question from the truth"])])
for x0 in (31.5, 66.0):
    ax.annotate("", xy=(x0 + 3.0, 22), xytext=(x0, 22),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=MUTED, mutation_scale=9))

os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig1_overview_v12.pdf")); fig.savefig(os.path.join(out, "fig1_overview_v12.png"), dpi=300)
