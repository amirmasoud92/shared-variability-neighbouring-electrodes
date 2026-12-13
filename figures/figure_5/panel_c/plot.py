"""Figure 5c: median spike-triggered neighbour amplitude by distance class in five macaque sessions."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
d = S.read_csv(HERE, "neighbour_amplitude.csv")
classes = list(dict.fromkeys(d.distance_class_mm))
xs = np.arange(len(classes))
top, h = 12, 26

fig = S.figure_mm(132, 49)
ax = S.ax_mm(fig, 19, top, 77, h)
for s in S.SESSIONS:
    col, mk = S.SESSION_STYLE[s]
    y = d[d.session == s].set_index("distance_class_mm").loc[classes, "neighbour_amplitude_fraction"].values
    ax.plot(xs, y, color=col, lw=S.LW_SESS, marker=mk, ms=S.MS_SESS, mec="white", mew=0.4, label=s)
S.refline(ax, 0)
ax.set_xlim(-0.25, len(classes) - 0.75)
ax.set_xticks(xs)
ax.set_xticklabels(classes, fontsize=S.FS_TICK)
ax.set_xlabel("Inter-electrode distance (mm)")
S.outward(ax)
ax.set_ylim(0, 0.3)
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_ylabel("Neighbour amplitude\n(fraction of trigger trough)", linespacing=1.05)
# Indy sessions labelled at their line ends
last = d[d.distance_class_mm == classes[-1]].set_index("session").neighbour_amplitude_fraction
S.end_labels(ax, [(last[s], s, S.TXT_MONKEY["Indy"]) for s in ["Indy 1", "Indy 2", "Indy 3"]], x_text=4.32, h_mm=h,
             gap_mm=3.0, leader_x=(4.09, 4.29))
ax.legend(handles=S.session_legend_handles(), loc="upper left", bbox_to_anchor=S.fig_xy(fig, 112, top),
          bbox_transform=fig.transFigure, fontsize=S.FS_TICK, handlelength=2.2, borderaxespad=0.0, labelspacing=0.5)
S.title(fig, 1, 4.28, "Spike-triggered amplitude highest at 0.4 mm")
S.save(fig, HERE)
