"""Shared palette, type scale and small helpers for the panel scripts.

Panels are drawn at their printed size in millimetres (full-width figures print 150 mm wide), so the point sizes below
are printed sizes.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4  # inches per mm

# neutrals
INK = "#1d1f23"    # primary text, means and pooled estimates
INK2 = "#4f535a"   # secondary text, tick labels
RULE = "#7d8188"   # axis lines and reference lines
GREY = "#a7abb1"   # individual participants

# categories
T11 = "#7b3a6e"    # participant T11
MONKEY = {"N": "#2f8a7e", "L": "#b8841f", "Indy": "#1f5fa8"}
TXT_MONKEY = {"N": "#2c8276", "L": "#986d1a", "Indy": "#1f5fa8"}  # darker shades for text in the macaque colours
INDY_SHADE = {"Indy 1": "#0d2f5a", "Indy 2": MONKEY["Indy"], "Indy 3": "#76a5de"}  # dark, medium, light Indy blue
SESSION_STYLE = {  # macaque session: (colour, marker)
    "N": (MONKEY["N"], "o"), "L": (MONKEY["L"], "o"),
    "Indy 1": (INDY_SHADE["Indy 1"], "o"), "Indy 2": (INDY_SHADE["Indy 2"], "s"), "Indy 3": (INDY_SHADE["Indy 3"], "^")}
TXT_SESSION = {"N": TXT_MONKEY["N"], "L": TXT_MONKEY["L"],  # session text colours (>= 4.5:1 contrast on white)
               "Indy 1": "#0d2f5a", "Indy 2": "#1f5fa8", "Indy 3": "#5577a0"}
SESSIONS = ["N", "L", "Indy 1", "Indy 2", "Indy 3"]
BANK_TINT = {1: "#fcfcfd", 2: "#c4c7cc", 3: "#90949b"}  # connector banks

# sequential map for correlation maps
SEQ_BLUE = LinearSegmentedColormap.from_list("seqblue", ["#f4f6f8", "#c3d3e5", "#7fa1c8", "#3d6a9d", "#173a5e"], N=256)

# type scale (pt)
FS_TICK = 9.0     # tick labels, legends, annotations, keys
FS_LAB = 9.5      # axis labels, colour-bar labels, sub-axes titles
FS_TITLE = 10.0   # panel titles

# mark specifications
LW_IND = 0.9      # individual participant lines
LW_T11 = 1.2      # T11 lines
LW_MEAN = 1.6     # mean or median lines
LW_CI = 1.2       # interval of a mean or pooled estimate
LW_ERR = 1.0      # interval of one participant or session
LW_PAIR = 0.8     # connector between two conditions of one participant or session
LW_SESS = 1.1     # macaque session lines
LW_REF = 0.7      # reference (zero) lines
MS_SMALL = 2.6    # markers on participant lines
MS_PT = 3.4       # stand-alone participant points
MS_SESS = 3.8     # macaque session markers
MS_MEAN = 4.4     # mean circles
MS_POOL = 4.8     # pooled diamonds


def setup():
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_LAB,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK,
        "axes.edgecolor": RULE, "axes.labelcolor": INK, "axes.linewidth": 0.8, "axes.titlecolor": INK,
        "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2.5,
        "lines.linewidth": 1.4, "lines.markersize": 4.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2, "legend.handletextpad": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
        "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    })


def pcol(p):
    """Participant colour: T11 plum, everyone else grey."""
    return T11 if p == "T11" else GREY


def figure_mm(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def ax_mm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the figure's top-left corner (x right, y down)."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def fig_xy(fig, x_mm, y_mm):
    """Figure fraction of a point given in mm from the top-left corner."""
    W, H = fig.get_size_inches() / MM
    return x_mm / W, 1 - y_mm / H


def title(fig, x_mm, y_mm, text):
    """Left-aligned panel title; y_mm is the baseline of the first line (further lines at a fixed pitch)."""
    W, H = fig.get_size_inches() / MM
    pitch = 1.18 * FS_TITLE * 25.4 / 72
    for k, line in enumerate(text.split("\n")):
        fig.text(x_mm / W, 1 - (y_mm + k * pitch) / H, line, fontsize=FS_TITLE, color=INK, ha="left", va="baseline")


def outward(ax, pts=3, which=("left", "bottom")):
    for s in which:
        ax.spines[s].set_position(("outward", pts))


def refline(ax, v, axis="y", **kw):
    kw = {"color": RULE, "lw": LW_REF, "zorder": 0.5, **kw}
    return ax.axhline(v, **kw) if axis == "y" else ax.axvline(v, **kw)


def no_spine(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def minus(ax, axis="y", fmt="{:g}"):
    """Typographic minus on numeric tick labels."""
    if axis in ("y", "both"):
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels([fmt.format(t).replace("-", "−") for t in ax.get_yticks()])
    if axis in ("x", "both"):
        ax.set_xticks(ax.get_xticks())
        ax.set_xticklabels([fmt.format(t).replace("-", "−") for t in ax.get_xticks()])


def key_row(ax, items, y, ms=MS_SESS):
    """Open/filled marker key on an axis-off strip (x and y in mm): items = [(x, filled, text), ...]."""
    for x, filled, t in items:
        ax.plot(x, y, "o", ms=ms, mfc=INK2 if filled else "white", mec=INK2, mew=0.8, clip_on=False)
        ax.text(x + 2.0, y, t, fontsize=FS_TICK, color=INK2, va="center")


def reference_key(fig, x_mm, y_mm, stacked=False):
    """Key for the open (common average) and filled (ZCA whitened) markers; one row, or two rows if stacked."""
    W, _ = fig.get_size_inches() / MM
    h = 9 if stacked else 6
    key = ax_mm(fig, 0, y_mm, W, h)
    key.set_xlim(0, W)
    key.set_ylim(0, h)
    key.axis("off")
    zca = "ZCA whitened (250–5000 Hz, good channels)"
    if stacked:
        key_row(key, [(x_mm, False, "Common average")], 6.5)
        key_row(key, [(x_mm, True, zca)], 2.5)
    else:
        key_row(key, [(x_mm, False, "Common average"), (x_mm + 31.5, True, zca)], 3.0)


def end_labels(ax, items, x_text, h_mm, gap_mm=3.0, leader_x=None, fs=None, weight="normal", ha="left", bbox=None):
    """Direct labels at line ends: items = [(y_end, text, colour)]. Labels closer than gap_mm are grouped, and each group
    is centred on the mean of its line ends (groups merge until every two labels are gap_mm apart), inside the y limits;
    a thin leader joins a moved label to its line end, leader_x = (x at the line end, x at the label)."""
    lo, hi = ax.get_ylim()
    g = gap_mm * (hi - lo) / h_mm
    lo_b, hi_b = lo + 0.5 * g, hi - 0.5 * g
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    tgt = [items[i][0] for i in order]
    groups = [[k] for k in range(len(tgt))]

    def start(grp):
        s0 = sum(tgt[k] for k in grp) / len(grp) - (len(grp) - 1) * g / 2
        return min(max(s0, lo_b), hi_b - (len(grp) - 1) * g)
    while True:
        st0 = [start(grp) for grp in groups]
        for j in range(len(groups) - 1):
            if st0[j + 1] - (st0[j] + (len(groups[j]) - 1) * g) < g - 1e-12:
                groups[j] = groups[j] + groups.pop(j + 1)
                break
        else:
            break
    ys = [s0 + q * g for grp, s0 in zip(groups, st0) for q in range(len(grp))]
    for k, i in enumerate(order):
        y0, t, col = items[i]
        if leader_x is not None and abs(ys[k] - y0) > 1e-12:
            ax.plot([leader_x[0], leader_x[1]], [y0, ys[k]], color=col, lw=0.5, clip_on=False, zorder=1)
        ax.text(x_text, ys[k], t, color=col, fontsize=fs or FS_TICK, fontweight=weight, ha=ha, va="center", clip_on=False,
                zorder=6, bbox=bbox)


def read_csv(folder, name):
    """Read a panel's data file, parsing every float exactly as written."""
    return pd.read_csv(os.path.join(folder, name), float_precision="round_trip")


def save(fig, folder):
    fig.savefig(os.path.join(folder, "panel.pdf"))
    fig.savefig(os.path.join(folder, "panel.png"), dpi=600)
    plt.close(fig)
