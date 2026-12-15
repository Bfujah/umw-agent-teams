"""P4 design figure v13 (v12 with the arrows starting below the coordinator label, not inside it): three ways a team can split the work. (a) by expert (A3M2), (b) by line (A3LM2, A3LM2R),
(c) by batch with lines mixed (A3BM2R). Same icon style as make_fig_agents.py; no results.
Usage: python make_fig_teams.py <out_dir>"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Wedge
from matplotlib import font_manager

out = sys.argv[1] if len(sys.argv) > 1 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans",
                     "font.size": 7, "pdf.fonttype": 42})
INK, MUTED, EDGE = "#0b0b0b", "#52514e", "#9a9993"
BLUE, ORANGE, RED, BOARD = "#2a78d6", "#eb6834", "#c0392b", "#5577aa"
ROLE = {"coord": "#e8a585", "S": "#cfe0f7", "F": "#f6d6d0", "C": "#d7ecd9", "D": "#ece3f6",
        "line": "#f6e7b8", "batch": "#e3e3e3"}

fig = plt.figure(figsize=(7.1, 3.7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")


def human(x, y, s=1.0):
    ax.add_patch(Circle((x, y + 1.25 * s), 0.75 * s, fc="#f2d2c0", ec=INK, lw=0.6))
    ax.add_patch(Wedge((x, y - 0.35 * s), 1.35 * s, 0, 180, fc="#6c8ebf", ec=INK, lw=0.6))


def bot(x, y, col, label=None, s=1.0, sub=None):
    ax.add_patch(FancyBboxPatch((x - 1.2 * s, y - 1.0 * s), 2.4 * s, 2.0 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.5 * s}", fc=col, ec=INK, lw=0.6))
    ax.plot([x, x], [y + 1.0 * s, y + 1.6 * s], color=INK, lw=0.6)
    ax.add_patch(Circle((x, y + 1.75 * s), 0.22 * s, fc=INK, ec=INK))
    for dx in (-0.45, 0.45):
        ax.add_patch(Circle((x + dx * s, y + 0.15 * s), 0.2 * s, fc=INK, ec=INK))
    ax.plot([x - 0.4 * s, x + 0.4 * s], [y - 0.45 * s, y - 0.45 * s], color=INK, lw=0.6)
    if label:
        ax.text(x, y - 1.5 * s, label, ha="center", va="top", fontsize=6.0, color=INK)
    if sub:
        ax.text(x, y - 1.5 * s - 1.8, sub, ha="center", va="top", fontsize=5.6, color=MUTED)


def board(x, y, w, h):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#dfe9f8", ec=BOARD, lw=0.7))
    for i in range(1, 3):
        ax.plot([x - w / 2, x + w / 2], [y - h / 2 + i * h / 3] * 2, color="#9fb6d8", lw=0.4)
    for f in (0.25, 0.5, 0.75):
        ax.plot([x - w / 2 + f * w] * 2, [y - h / 2, y + h / 2], color="#9fb6d8", lw=0.4)
    ax.text(x, y - h / 2 - 0.5, "shared board", ha="center", va="top", fontsize=6.0)


def arr(x0, y0, x1, y1, col=MUTED, ls="-", lw=0.7, both=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", lw=lw, color=col, mutation_scale=6, ls=ls))


def panel(x, w, letter, title, sub):
    ax.add_patch(FancyBboxPatch((x, 1), w, 50, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=EDGE, lw=0.7))
    ax.text(x + 0.8, 50.2, letter, fontsize=9, fontweight="bold", va="top")
    ax.text(x + 3.2, 50.1, title, fontsize=7.2, fontweight="bold", va="top")
    for i, line in enumerate(sub):
        ax.text(x + 3.2, 47.6 - 1.9 * i, line, fontsize=5.9, color=MUTED, va="top")


def team(x0, w, kind):
    cx = x0 + w / 2
    human(x0 + 4.0, 38.0, 1.0); arr(x0 + 5.8, 38.0, cx - 1.8, 38.0, RED)
    bot(cx, 38.2, ROLE["coord"], "coordinator", 1.15)
    xs = [x0 + w * f for f in (0.16, 0.39, 0.61, 0.84)]
    if kind == "expert":
        labs = [("S", "strength", "all welds"), ("F", "fault", "all welds"), ("C", "condition", "all welds"),
                ("D", "domain", "all welds")]
    elif kind == "line":
        labs = [("line", "L1 agent", "38 welds"), ("line", "L2 agent", "26 welds"), ("line", "L3 agent", "38 welds"),
                ("line", "L4 agent", "26 welds")]
    else:
        labs = [("batch", "B1 agent", "32 welds"), ("batch", "B2 agent", "32 welds"), ("batch", "B3 agent", "32 welds"),
                ("batch", "B4 agent", "32 welds")]
    for x, (k, lab, sub) in zip(xs, labs):
        bot(x, 25.5, ROLE[k], lab, 1.0, sub)
        arr(cx + (x - cx) * 0.10, 34.1, x, 28.0, BLUE, both=(kind != "expert"))
        arr(x, 20.4, cx + (x - cx) * 0.62, 12.6, BOARD, ls="--", lw=0.6)
    board(cx, 10.0, w * 0.62, 5.0)
    if kind == "expert":
        arr(cx, 12.6, cx, 34.1, ORANGE, lw=1.0)
        ax.text(cx, 3.6, "each runs one model on every weld;\nthe coordinator applies the decision rule to all",
                ha="center", va="center", fontsize=5.8, color=MUTED, linespacing=1.1)
    elif kind == "line":
        ax.text(cx, 3.6, "each applies the decision rule to its own line;\nthe coordinator merges four short answers",
                ha="center", va="center", fontsize=5.8, color=MUTED, linespacing=1.1)
    else:
        ax.text(cx, 3.6, "each applies all four line rules to a\nquarter of the list; maintenance as counts",
                ha="center", va="center", fontsize=5.8, color=MUTED, linespacing=1.1)


W = 32.0
panel(1, W, "a", "Split by expert (A3M2)", ["one sub-agent per expert;", "it replies \"done\""])
team(1, W, "expert")
panel(34, W, "b", "Split by line (A3LM2, A3LM2R)", ["one sub-agent per line, all four experts", "for that line's welds only"])
team(34, W, "line")
panel(67, W, "c", "Split by batch (A3BM2R)", ["one sub-agent per quarter of the list,", "lines mixed, all four experts"])
team(67, W, "batch")


# v12: print-size fonts (Chenhui: 8 to 9 pt where possible); scale small text up
for _t in fig.findobj(match=lambda o: hasattr(o, "get_fontsize") and hasattr(o, "set_fontsize")):
    try:
        _fs = _t.get_fontsize()
        _t.set_fontsize(min(max(_fs * 1.25, 7.5), 10.5) if _fs < 9 else _fs)
    except Exception:
        pass
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_teams_v13.pdf")); fig.savefig(os.path.join(out, "fig_teams_v13.png"), dpi=300)
