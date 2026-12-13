"""Dark 'observatory' style: near-black surface, recessive axes, glowing marks."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

BG = "#0b0d12"
PANEL = "#10131a"
GRID = "#232733"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
BLUE = "#338ced"      # trained network (series 1)
ORANGE = "#e76624"    # control task (series 2)
AQUA = "#00a888"      # series 3
GRAY = "#6b7080"      # untrained / chance
GOLD = "#f2b84b"      # single highlight accent

# ordinal ramp for position along the line: deep blue -> ice (single hue, lightness increases)
POS_CMAP = LinearSegmentedColormap.from_list(
    "pos", ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#e3f0ff"])
# time ramp for trajectories: ember -> gold -> white
TIME_CMAP = LinearSegmentedColormap.from_list("time", ["#5a1d06", "#c4501a", "#e76624", "#f2b84b", "#fff4d6"])


def apply():
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": TEXT, "axes.titlelocation": "left", "legend.frameon": False,
        "legend.labelcolor": TEXT, "lines.linewidth": 2, "savefig.dpi": 200, "axes.axisbelow": True,
    })


def glow_line(ax, x, y, color, lw=2.0, layers=8, spread=5.0, alpha=0.06, z=None, **kw):
    """Draw a line with a soft halo (stacked translucent strokes)."""
    args = (x, y) if z is None else (x, y, z)
    for i in range(layers, 0, -1):
        ax.plot(*args, color=color, lw=lw + spread * i / layers * 2, alpha=alpha, solid_capstyle="round", **kw)
    return ax.plot(*args, color=color, lw=lw, solid_capstyle="round", **kw)


def glow_scatter(ax, x, y, color, s=30, layers=6, z=None, **kw):
    args = (x, y) if z is None else (x, y, z)
    for i in range(layers, 0, -1):
        ax.scatter(*args, s=s * (1 + 2.5 * i), color=color, alpha=0.05, lw=0, **kw)
    return ax.scatter(*args, s=s, color=color, lw=0, **kw)


def headline(fig, title, sub=None, y=0.975):
    import textwrap
    w_in = fig.get_figwidth()
    fig.text(0.02, y, title, fontsize=16, fontweight="bold", color=TEXT, va="top")
    if sub:
        sub = "\n".join(textwrap.wrap(sub, int(w_in * 13.5)))
        fig.text(0.02, y - 0.5 / fig.get_figheight(), sub, fontsize=10, color=TEXT2, va="top", linespacing=1.4)


def footer(fig, text):
    fig.text(0.02, 0.012, text, fontsize=7.5, color="#5d6270", va="bottom")


def blend(c, bg=BG, a=0.5):
    c, bg = np.array(to_rgb(c)), np.array(to_rgb(bg))
    return tuple(a * c + (1 - a) * bg)


def dark3d(ax):
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis.line.set_color(GRID)
        axis._axinfo["grid"]["color"] = (0.14, 0.15, 0.2, 1)
        axis._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(colors="#4b5060", labelsize=6)
