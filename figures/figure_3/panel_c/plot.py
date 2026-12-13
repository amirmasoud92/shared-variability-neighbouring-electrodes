"""Figure 3c: local excess before and after removing array-wide components, and on interior electrodes."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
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

fig = S.figure_mm(150, 58)
H = 36
ax = S.ax_mm(fig, 22, 11.5, 118, H)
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
ax.set_xlim(-0.75, len(conds) - 0.25)  # room for the line-end labels
ax.set_ylim(-0.03, 0.14)
ax.set_yticks([0, 0.05, 0.1])
S.minus(ax, "y")
ax.set_ylabel("Local excess (r)")
S.outward(ax, which=("left",))
# direct labels for T11 and T3 at both line ends (white boxes keep the zero line out of the labels)
box = dict(boxstyle="square,pad=0.1", fc="white", ec="none")
lab_col = {"T11": S.T11, "T3": S.INK2}
S.end_labels(ax, [(wide.loc[p, conds[0]], p, lab_col[p]) for p in ("T11", "T3")], x_text=-0.14, h_mm=H, gap_mm=3.9,
             leader_x=(-0.05, -0.12), fs=S.FS_LAB, weight="bold", ha="right", bbox=box)
S.end_labels(ax, [(wide.loc[p, conds[-1]], p, lab_col[p]) for p in ("T11", "T3")], x_text=4.44, h_mm=H, gap_mm=3.9,
             leader_x=(4.05, 4.42), fs=S.FS_LAB, weight="bold", ha="left", bbox=box)
ax.legend(handles=[Line2D([], [], ls="none", marker="D", ms=S.MS_POOL, color=S.INK, mec="white", mew=0.6,
                          label="Pooled, Hartung–Knapp 95% interval")],
          loc="upper right", fontsize=S.FS_TICK, handletextpad=0.3, borderaxespad=0.1)
S.title(fig, 1, 4.53, "Small negative local excess in T11 after removal")
S.save(fig, HERE)
