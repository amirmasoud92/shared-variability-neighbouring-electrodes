"""Figure 3c: local excess before and after removing array-wide components, and on interior electrodes."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
vals = S.read_csv(HERE, "participant_values.csv")
pooled = S.read_csv(HERE, "pooled_estimates.csv")
conds = list(pooled.condition)
wide = vals.pivot(index="participant", columns="condition", values="local_excess_r")[conds]
participants = list(dict.fromkeys(vals.participant))

fig = S.figure_mm(160, 56)
ax = S.ax_mm(fig, 22, 10.5, 118, 36)
S.refline(ax, 0)
xs = np.arange(len(conds))
for p in participants:
    ax.plot(xs, wide.loc[p].values, color=S.pcol(p), lw=S.LW_T11 if p == "T11" else S.LW_IND, marker="o",
            ms=S.MS_SMALL, mew=0, zorder=3 if p == "T11" else 2)
for i, r in enumerate(pooled.itertuples()):
    ax.plot([i + 0.24] * 2, [r.ci95_low, r.ci95_high], color=S.INK, lw=S.LW_CI, solid_capstyle="butt", zorder=4)
    ax.plot(i + 0.24, r.pooled_r, "D", ms=S.MS_POOL, color=S.INK, mec="white", mew=0.6, zorder=5)
ax.set_xticks(xs)
ax.set_xticklabels(["Residual", "Array mean\nremoved", "PC1\nremoved", "PC1–3\nremoved", "Interior\nelectrodes"],
                   linespacing=1.05)
ax.tick_params(axis="x", length=0, pad=3)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(-0.35, len(conds) - 0.35)
ax.set_ylim(-0.03, 0.14)
ax.set_yticks([0, 0.05, 0.1])
S.minus(ax, "y")
ax.set_ylabel("Local excess (r)")
S.outward(ax, which=("left",))
# direct labels: "T11" on its line just right of the last point, "T3" under its line
on_line = mtransforms.offset_copy(ax.transData, fig=fig, y=-0.716 * S.FS_LAB / 2, units="points")
ax.text(4.07, wide.loc["T11", "interior_electrodes"], "T11", transform=on_line, color=S.T11, fontsize=S.FS_LAB,
        fontweight="bold", ha="left", va="baseline", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax.text(3.5, wide.loc["T3", ["pc1_3_removed", "interior_electrodes"]].min() - 0.003, "T3", color=S.INK2, fontsize=S.FS_LAB,
        fontweight="bold", ha="center", va="top")
ax.legend(handles=[Line2D([], [], ls="none", marker="D", ms=S.MS_POOL, color=S.INK, mec="white", mew=0.6,
                          label="Pooled, Hartung–Knapp 95% interval")],
          loc="upper right", fontsize=S.FS_TICK, handletextpad=0.3, borderaxespad=0.1)
S.title(fig, 1, 4.28, "Small negative local excess in T11 after removal")
S.save(fig, HERE)
