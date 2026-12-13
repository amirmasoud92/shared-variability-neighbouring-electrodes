"""Figure 6b: mixing simulation; local excess of 10-ms power for real, time-shifted and mixed signals (120-s segments)."""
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
d = S.read_csv(HERE, "mixing_simulation.csv")
cond = ["real_common_average", "real_whitened", "time_shifted_common_average", "mixed_common_average", "mixed_whitened"]
filled = [False, True, False, False, True]
xp = [0, 0.9, 2.1, 3.3, 4.2]
top, h = 26, 30

fig = S.figure_mm(70, 68)
S.reference_key(fig, 3.0, 11.5, stacked=True)
ax = S.ax_mm(fig, 22, top, 44, h)
S.refline(ax, 0)
for s in S.SESSIONS:
    col, mk = S.SESSION_STYLE[s]
    v = d[d.session == s].set_index("condition").loc[cond, "local_excess_r"].values
    ax.plot(xp[:2], v[:2], color=col, lw=S.LW_SESS, zorder=2)
    ax.plot(xp[3:], v[3:], color=col, lw=S.LW_SESS, zorder=2)
    for x, y, f in zip(xp, v, filled):
        ax.plot(x, y, mk, ms=S.MS_SESS, mfc=col if f else "white", mec=col, mew=0.8, zorder=3)
ax.set_xticks([np.mean(xp[:2]), xp[2], np.mean(xp[3:])])
ax.set_xticklabels(["Real", "Time-\nshifted", "Mixed\n(s = 1)"], linespacing=1.05)
ax.tick_params(axis="x", length=0, pad=3)
ax.set_xlim(-0.45, 4.65)
ax.set_ylim(-0.01, 0.11)
ax.set_yticks([0, 0.05, 0.1])
S.minus(ax, "y")
ax.spines["bottom"].set_visible(False)
S.outward(ax, which=("left",))
ax.set_ylabel("Local excess (r), 10-ms\npower, 120-s segments", linespacing=1.05)
for x0, x1 in [(xp[0], xp[1]), (xp[3], xp[4])]:  # brackets under the paired conditions
    ax.plot([x0 - 0.12, x1 + 0.12], [-0.0088] * 2, color=S.RULE, lw=0.7, clip_on=False, solid_capstyle="butt")
handles = [Line2D([], [], color=S.SESSION_STYLE[s][0], marker=S.SESSION_STYLE[s][1], ms=S.MS_SESS,
                  mec=S.SESSION_STYLE[s][0], mfc=S.SESSION_STYLE[s][0], lw=S.LW_SESS, label=s) for s in S.SESSIONS]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 1.03), fontsize=S.FS_TICK, ncol=1, handlelength=1.1,
          handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
S.title(fig, 1, 4.53, "Whitening removes nearly all\nof a simulated mixing excess")
S.save(fig, HERE)
