"""Figure 1b: residual correlation minus far-pair correlation by inter-electrode distance (held-out sessions)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
prof = S.read_csv(HERE, "participant_profiles.csv")
mean = S.read_csv(HERE, "mean_profile.csv")

fig = S.figure_mm(80, 60)
ax = S.ax_mm(fig, 20, 10, 58, 38)
S.refline(ax, 0)
for p, g in prof.groupby("participant", sort=False):
    if p != "T11":
        ax.plot(g.distance_mm.values, g.local_excess_r.values, color=S.GREY, lw=S.LW_IND, zorder=2)
t11 = prof[prof.participant == "T11"]
ax.plot(t11.distance_mm.values, t11.local_excess_r.values, color=S.T11, lw=S.LW_T11, zorder=3)
band_style = dict(color=S.INK, alpha=0.16, lw=0)
ax.fill_between(mean.distance_mm.values, mean.ci95_low.values, mean.ci95_high.values, zorder=1, **band_style)
mean_style = dict(color=S.INK, lw=S.LW_MEAN, marker="o", ms=S.MS_PT, mec="white", mew=0.5)
ax.plot(mean.distance_mm.values, mean.mean_excess_r.values, zorder=4, **mean_style)

ax.set_xlim(0.3, 2.08)
ax.set_xticks([0.4, 0.8, 1.2, 1.6, 2.0])
ax.set_ylim(-0.02, 0.085)
ax.set_yticks([-0.02, 0, 0.02, 0.04, 0.06, 0.08])
S.minus(ax, "y")
ax.set_xlabel("Inter-electrode distance (mm)")
ax.set_ylabel("Residual r minus far-pair r")
y04 = mean.loc[np.isclose(mean.distance_mm, 0.4), "mean_excess_r"].iloc[0]
ax.annotate("0.4 mm:\nlocal excess", xy=(0.4, y04), xytext=(0.6, 0.071), fontsize=S.FS_TICK, color=S.INK, ha="left",
            va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=S.INK, lw=0.6, shrinkA=1.0, shrinkB=2.5))
ax.legend(handles=[Line2D([], [], color=S.GREY, lw=S.LW_IND), Line2D([], [], color=S.T11, lw=S.LW_T11),
                   (Patch(**band_style), Line2D([], [], **mean_style))],
          labels=["T5–T10", "T11", "Mean of 7,\n95% t interval"],
          loc="upper right", fontsize=S.FS_TICK, handlelength=1.8, borderaxespad=0.2)
S.outward(ax)
S.title(fig, 1, 4.28, "Excess highest at 0.4 mm; small and negative in T11")
S.save(fig, HERE)
