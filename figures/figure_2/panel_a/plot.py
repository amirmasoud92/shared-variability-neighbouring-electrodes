"""Figure 2a: local excess per participant with the random-effects pooled estimate."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
est = S.read_csv(HERE, "participant_estimates.csv")  # rows in plotting order, bottom to top
pool = S.read_csv(HERE, "pooled_estimate.csv").iloc[0]

fig = S.figure_mm(56, 102)
top = 24.0
ax = S.ax_mm(fig, 17, top, 30, 66)
# held-out participants keep their order; T2 and T3 (other task) form their own group below them
other = est[est.other_task.astype(bool)]
held = est[~est.other_task.astype(bool)]
y_oth = np.arange(len(other)) + 1.6
y_lab = y_oth[-1] + 1.15  # row of the "Other task" label
y_held = np.arange(len(held)) + y_lab + 1.35
est = pd.concat([other, held], ignore_index=True)
ys = np.concatenate([y_oth, y_held])
yp = 0.2  # row of the pooled estimate
S.refline(ax, 0, axis="x")
ax.plot([pool.prediction_low, pool.prediction_high], [yp, yp], color=S.INK2, lw=0.7, ls=(0, (2.2, 1.6)), zorder=2)
for yv, r in zip(ys, est.itertuples()):
    col = S.T11 if r.participant == "T11" else S.INK2
    ax.plot([r.bar_low, r.bar_high], [yv, yv], color=col, lw=S.LW_ERR, solid_capstyle="butt", zorder=2)
    ax.plot(r.local_excess_r, yv, "o", ms=S.MS_MEAN, mfc="white" if r.other_task else col, mec=col, mew=0.9, zorder=3)
    ax.text(0.178, yv, f"{r.n_sessions}", ha="right", va="center", fontsize=S.FS_TICK, color=S.INK2)
ax.plot([pool.ci95_low, pool.ci95_high], [yp, yp], color=S.INK, lw=1.8, solid_capstyle="butt", zorder=3)
ax.plot(pool.pooled_r, yp, "D", ms=S.MS_POOL, color=S.INK, mec="white", mew=0.6, zorder=4)
ax.text(0.178, ys[-1] + 1.3, "Sessions", ha="right", va="center", fontsize=S.FS_TICK, color=S.INK2)
ax.text(0, y_lab, "Other task", transform=mtransforms.offset_copy(ax.get_yaxis_transform(), fig=fig, x=-3, units="points"),
        ha="right", va="center", fontsize=S.FS_TICK, color=S.INK2, style="italic")

ax.set_xlim(-0.06, 0.15)
ax.set_ylim(-0.6, ys[-1] + 1.9)
ax.set_xticks([-0.05, 0, 0.05, 0.10, 0.15])
S.minus(ax, "x")
ax.set_yticks(list(ys) + [yp])
ax.set_yticklabels(list(est.participant) + ["Pooled"])
for tl in ax.get_yticklabels():
    tl.set_color(S.T11 if tl.get_text() == "T11" else S.INK)
    if tl.get_text() == "Pooled":
        tl.set_fontweight("bold")
ax.tick_params(axis="y", length=0, pad=3)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Local excess (r)")
S.outward(ax, which=("bottom",))
handles = [
    Line2D([], [], ls="none", marker="o", ms=S.MS_MEAN, color=S.INK2, label="Held-out sessions"),
    Line2D([], [], ls="none", marker="o", ms=S.MS_MEAN, mfc="white", mec=S.INK2, mew=0.9, label="T2, T3 (other task)"),
    Line2D([], [], color=S.INK, lw=1.8, marker="D", ms=S.MS_POOL, mec="white", mew=0.6, label="Pooled, nine participants")]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=S.fig_xy(fig, 0.6, top - 2.0), bbox_transform=fig.transFigure,
          ncol=1, fontsize=S.FS_TICK, handletextpad=0.5, handlelength=1.6, labelspacing=0.3, borderpad=0.0,
          borderaxespad=0.0)
S.title(fig, 1, 4.53, "Local excess by participant")
S.save(fig, HERE)
