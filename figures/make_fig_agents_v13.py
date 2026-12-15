"""P4 design figure, v13: same content as v12, laid out again with fixed print-size fonts (7.5 to 10 pt)
so that no label leaves its box. Fixes from v12: the 'policy per weld' box is sized to its text; 'answer by
reference' no longer runs into the decisions board; 'read_board' stays inside panels b and c; ANSWER stays
inside panel c; the A1M2D subtitle no longer touches the panel d title.
Usage: python make_fig_agents_v13.py <out_dir>"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Wedge
from matplotlib import font_manager

out = sys.argv[1] if len(sys.argv) > 1 else "."
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in names else "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
INK, MUTED, EDGE = "#0b0b0b", "#52514e", "#9a9993"
BLUE, ORANGE, RED, BOARD = "#2a78d6", "#eb6834", "#c0392b", "#5577aa"
ROLE = {"agent": "#f3c9b4", "coord": "#e8a585", "S": "#cfe0f7", "F": "#f6d6d0", "C": "#d7ecd9", "D": "#ece3f6"}
FS, FS_S, FS_H, FS_T = 8.0, 7.5, 8.0, 8.8   # label, small note, row heading, panel title

fig = plt.figure(figsize=(7.1, 5.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 79); ax.axis("off")


def human(x, y, s=1.0):
    ax.add_patch(Circle((x, y + 1.25 * s), 0.75 * s, fc="#f2d2c0", ec=INK, lw=0.6))
    ax.add_patch(Wedge((x, y - 0.35 * s), 1.35 * s, 0, 180, fc="#6c8ebf", ec=INK, lw=0.6))


def bot(x, y, col, label=None, s=1.0, fs=FS):
    ax.add_patch(FancyBboxPatch((x - 1.2 * s, y - 1.0 * s), 2.4 * s, 2.0 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.5 * s}", fc=col, ec=INK, lw=0.6))
    ax.plot([x, x], [y + 1.0 * s, y + 1.6 * s], color=INK, lw=0.6)
    ax.add_patch(Circle((x, y + 1.75 * s), 0.22 * s, fc=INK, ec=INK))
    for dx in (-0.45, 0.45):
        ax.add_patch(Circle((x + dx * s, y + 0.15 * s), 0.2 * s, fc=INK, ec=INK))
    ax.plot([x - 0.4 * s, x + 0.4 * s], [y - 0.45 * s, y - 0.45 * s], color=INK, lw=0.6)
    if label:
        ax.text(x, y - 1.35 * s, label, ha="center", va="top", fontsize=fs, color=INK)


def box(x, y, txt, w, h=2.6, fc="#f4f3f0", ec=EDGE, fs=FS):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                                fc=fc, ec=ec, lw=0.6))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.0)


def code(x, y, txt, w, h=2.6):
    box(x, y, txt, w, h, fc="#eef4fc", ec=BOARD)


def board(x, y, w=6.0, h=4.2, label=None, fs=FS):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#dfe9f8", ec=BOARD, lw=0.7))
    for i in range(1, 4):
        ax.plot([x - w / 2, x + w / 2], [y - h / 2 + i * h / 4] * 2, color="#9fb6d8", lw=0.4)
    ax.plot([x - w / 2 + w / 3] * 2, [y - h / 2, y + h / 2], color="#9fb6d8", lw=0.4)
    if label:
        ax.text(x, y - h / 2 - 0.5, label, ha="center", va="top", fontsize=fs)


def arr(x0, y0, x1, y1, col=MUTED, ls="-", rad=0.0, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=col, mutation_scale=7, ls=ls, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


def lab(x, y, t, col=INK, fs=FS, ha="center", va="center", **k):
    ax.text(x, y, t, ha=ha, va=va, fontsize=fs, color=col, **k)


def panel(x, y, w, h, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=EDGE, lw=0.7))
    ax.text(x + 0.9, y + h - 0.7, letter, fontsize=10, fontweight="bold", va="top")
    ax.text(x + 3.2, y + h - 0.8, title, fontsize=FS_T, fontweight="bold", va="top")


# ---------------- a: roles (y 61 to 78)
panel(1, 61, 98, 17, "a", "Roles and tools (same model in every role)")
human(7.5, 69.6, 1.4)
lab(7.5, 66.4, "quality engineer", va="top")
lab(7.5, 64.4, "asks about N welds", MUTED, FS_S, va="top")
arr(10.4, 69.8, 20.6, 69.8, RED); lab(15.5, 70.6, "question", RED, FS_S, va="bottom")
bot(24.5, 69.8, ROLE["agent"], "one agent (A1)", 1.4)
bot(40, 69.8, ROLE["coord"], "coordinator (A3)", 1.4)
for i, (k, t) in enumerate((("S", "strength"), ("F", "fault"), ("C", "condition"), ("D", "domain"))):
    bot(54 + i * 7.6, 69.8, ROLE[k], t, 1.15, FS_S)
lab(65.4, 74.4, "expert sub-agents (A3): each has one validated model", MUTED, FS_S)
board(87.0, 70.4, 6.4, 4.4)
lab(87.0, 67.4, "shared board (M2)", fs=FS_S, va="top")
lab(87.0, 65.6, "written by code, keyed by weld", MUTED, FS_S, va="top")
code(95.8, 70.4, "critic", 5.0)
lab(95.8, 68.4, "code", MUTED, FS_S, va="top")

# ---------------- b: one agent (y 27.5 to 60)
panel(1, 27.5, 48.5, 32.5, "b", "One agent (A1)")
lab(4.2, 54.8, "M1: results in the conversation", ORANGE, FS_H, ha="left", fontweight="bold")
human(6, 48.2, 1.1); bot(15.5, 48.4, ROLE["agent"], None, 1.1)
box(32, 49.0, "experts", 8.4)
arr(8.0, 48.2, 13.9, 48.2, RED)
arr(17.3, 49.6, 27.6, 49.6, BLUE); lab(22.4, 50.4, "query_expert", BLUE, FS_S, va="bottom")
arr(27.6, 48.3, 17.3, 48.3, BLUE)
lab(32, 47.0, "rows into the conversation", BLUE, FS_S, va="top")
arr(15.5, 46.6, 37.6, 42.0, MUTED, rad=0.18)
lab(43.0, 42.0, "ANSWER", fontweight="bold")

lab(4.2, 39.0, "M2: shared board", BLUE, FS_H, ha="left", fontweight="bold")
human(6, 33.6, 1.1); bot(15.5, 33.8, ROLE["agent"], None, 1.1)
box(27.5, 34.4, "experts", 8.4); board(40.5, 34.4, 5.4, 3.4)
arr(8.0, 33.6, 13.9, 33.6, RED)
arr(17.3, 34.4, 23.2, 34.4, BLUE); lab(20.2, 35.2, "query", BLUE, FS_S, va="bottom")
arr(31.8, 34.4, 37.7, 34.4, BOARD, ls="--")
arr(40.5, 32.6, 16.8, 32.4, BLUE, rad=-0.2)
lab(28.5, 29.3, "read_board", BLUE, FS_S, va="center")

# ---------------- c: coordinator and expert sub-agents (y 27.5 to 60)
panel(50.5, 27.5, 48.5, 32.5, "c", "Coordinator and expert sub-agents (A3)")
lab(53.7, 54.8, "M1: values travel in the sub-agents' replies", ORANGE, FS_H, ha="left", fontweight="bold")
human(55.5, 48.2, 1.1); bot(63.5, 48.4, ROLE["coord"], None, 1.1)
for i, k in enumerate("SFCD"):
    bot(75.5 + i * 5.0, 49.2, ROLE[k], k, 0.9)
arr(57.5, 48.2, 61.9, 48.2, RED)
arr(65.3, 49.4, 73.6, 49.4, BLUE); lab(69.4, 50.3, "ask_expert", BLUE, FS_S, va="bottom")
arr(73.6, 48.2, 65.3, 48.2, ORANGE)
lab(82.5, 46.3, "reply: the values as text", ORANGE, FS_S, va="top")
arr(63.5, 46.6, 88.6, 42.0, MUTED, rad=0.12)
lab(93.6, 42.0, "ANSWER", fontweight="bold")

lab(53.7, 39.0, "M2: sub-agents only confirm; values on the board", BLUE, FS_H, ha="left", fontweight="bold")
human(55.5, 33.6, 1.1); bot(63.5, 33.8, ROLE["coord"], None, 1.1)
for i, k in enumerate("SFCD"):
    bot(71.8 + i * 4.6, 35.0, ROLE[k], None, 0.8)
board(93.0, 34.4, 5.4, 3.4)
arr(57.5, 33.6, 61.9, 33.6, RED)
arr(65.3, 34.6, 70.0, 35.0, BLUE)
arr(87.0, 35.0, 90.2, 35.0, BOARD, ls="--")
arr(93.0, 32.6, 64.8, 32.4, BLUE, rad=-0.16)
lab(78.8, 29.3, "read_board", BLUE, FS_S, va="center")

# ---------------- d: critic and the code reference (y 1 to 26.5)
panel(1, 1, 98, 25.5, "d", "Checks in code: a coverage critic, and code deciding each weld (the reference design)")
lab(4.2, 21.2, "Coverage critic (A1M2C, A3M2C)", fs=FS_H, ha="left", fontweight="bold")
bot(9.5, 12.0, ROLE["agent"], "agent or coordinator", 1.2)
lab(19.4, 12.2, "draft\nANSWER", fontweight="bold", linespacing=1.0)
arr(11.9, 12.2, 15.6, 12.2)
code(32.6, 12.2, "coverage critic", 13.2)
arr(23.1, 12.2, 25.9, 12.2)
arr(32.6, 13.6, 10.6, 15.0, ORANGE, rad=0.32)
lab(23.5, 18.3, "once: \"results missing for 5 welds\"", ORANGE, FS_S)
arr(39.3, 12.2, 42.6, 12.2)
lab(46.5, 12.2, "final\nANSWER", fontweight="bold", linespacing=1.0)
ax.plot([51.0, 51.0], [3, 22.5], color=EDGE, lw=0.6, ls=":")

lab(53.2, 21.2, "Reference (A1M2D): code decides each weld", fs=FS_H, ha="left", fontweight="bold")
box(57.2, 12.6, "experts", 8.4)
arr(61.5, 12.6, 63.7, 12.6, BOARD, ls="--")
code(68.8, 12.6, "decision rule\nper weld", 9.8, 4.6)
arr(73.8, 12.6, 76.4, 12.6, BOARD, ls="--")
board(80.2, 12.6, 7.2, 5.2)
lab(79.6, 9.4, "decisions + flags", fs=FS_S, va="top")
bot(94.8, 12.8, ROLE["agent"], None, 1.2)
lab(94.8, 16.3, "one agent", fs=FS_S)
arr(84.0, 13.8, 93.2, 13.8, BLUE); lab(88.6, 14.5, "query, count", BLUE, FS_S, va="bottom")
arr(93.2, 11.6, 84.0, 11.6, BLUE)
lab(89.6, 10.9, "answer by\nreference", BLUE, FS_S, va="top", linespacing=1.0)
human(94.8, 3.6, 1.0); arr(94.8, 5.6, 94.8, 10.6, RED)
lab(91.6, 3.9, "engineer: exceptions and batch questions", MUTED, FS_S, ha="right")

os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_agents_v13.pdf")); fig.savefig(os.path.join(out, "fig_agents_v13.png"), dpi=300)
