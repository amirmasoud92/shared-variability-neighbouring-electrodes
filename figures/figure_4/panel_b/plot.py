"""Figure 4b: electrode-equivalent of compact, checkerboard and stride-2 layouts, real and shuffled trials."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
vals = S.read_csv(HERE, "participant_values.csv")
mci = S.read_csv(HERE, "mean_ci.csv").set_index(["layout", "trials"])
layouts = ["compact", "checkerboard", "stride2"]
names = {"compact": "Compact", "checkerboard": "Checkerboard", "stride2": "Stride 2"}

fig = S.figure_mm(104, 55)
ax = S.ax_mm(fig, 20, 17, 82, 33)
S.refline(ax, 0)
for i, lay in enumerate(layouts):
    for r in vals[vals.layout == lay].itertuples():
        col = S.pcol(r.participant)
        ax.plot([i - 0.17, i + 0.17], [r.real_pct, r.shuffled_pct], color=col, lw=S.LW_PAIR, zorder=2)
        ax.plot(i - 0.17, r.real_pct, "o", ms=S.MS_PT, color=col, mew=0, zorder=3)
        ax.plot(i + 0.17, r.shuffled_pct, "o", ms=S.MS_PT, mfc="white", mec=col, mew=0.8, zorder=3)
    for dx, mode in [(-0.36, "real"), (0.36, "shuffled")]:
        m = mci.loc[(lay, mode)]
        ax.plot([i + dx] * 2, [m.ci95_low, m.ci95_high], color=S.INK, lw=S.LW_CI, solid_capstyle="butt", zorder=4)
        ax.plot(i + dx, m.mean_pct, "o", ms=S.MS_MEAN, mfc=S.INK if mode == "real" else "white", mec=S.INK, mew=0.9,
                zorder=5)
# compact-layout means printed beside their markers
for x, mode, ha in [(-0.44, "real", "right"), (0.44, "shuffled", "left")]:
    m = mci.loc[("compact", mode), "mean_pct"]
    ax.text(x, m, f"{m:+.1f}%".replace("-", "−"), ha=ha, va="center", fontsize=S.FS_TICK, color=S.INK)
ax.text(-0.93, 1.5, "random", ha="left", va="bottom", fontsize=S.FS_TICK, color=S.INK2)  # zero line
ax.set_xticks(range(3))
ax.set_xticklabels([names[lay] for lay in layouts])
ax.tick_params(axis="x", length=0, pad=3)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(-0.95, 2.6)
ax.set_ylim(-52, 70)
ax.set_yticks([-40, -20, 0, 20, 40, 60])
S.minus(ax, "y")
ax.set_ylabel("Electrode-equivalent\n(% change vs random)", linespacing=1.05)
S.outward(ax, which=("left",))
handles = [Line2D([], [], ls="none", marker="o", ms=S.MS_PT, color=S.GREY, label="Real trials"),
           Line2D([], [], ls="none", marker="o", ms=S.MS_PT, mfc="white", mec=S.GREY, mew=0.8, label="Shuffled trials"),
           Line2D([], [], color=S.INK, lw=S.LW_CI, marker="o", ms=S.MS_MEAN, mec=S.INK, label="Mean, 95% t interval")]
ax.legend(handles=handles, loc="upper left", fontsize=S.FS_TICK, ncol=1, handlelength=1.6, borderaxespad=0.3,
          labelspacing=0.35)
S.title(fig, 1, 4.53, "Compact layouts decode like fewer\nelectrodes, shuffled or not")
S.save(fig, HERE)
