"""Figure 6a: local excess of 10-ms power and of the -4.5 sigma count with common average referencing and after ZCA
whitening, five macaque sessions (full session; 90% 30-s block-bootstrap intervals)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
d = S.read_csv(HERE, "local_excess.csv").set_index(["feature", "session", "reference"])
top, h = 23.5, 30
xs = np.arange(len(S.SESSIONS))

fig = S.figure_mm(100, 64)
S.reference_key(fig, 10.0, 11.5)
for k, (feat, name, ylim, yt) in enumerate([("power", "Power", (-0.0, 0.15), [0, 0.05, 0.1, 0.15]),
                                            ("count_4p5sigma", "−4.5σ count", (-0.03, 0.07),
                                             [-0.02, 0, 0.02, 0.04, 0.06])]):
    ax = S.ax_mm(fig, 21 + k * 39, top, 28, h)
    S.refline(ax, 0)
    for i, s in enumerate(S.SESSIONS):
        col, mk = S.SESSION_STYLE[s]
        v0 = d.loc[(feat, s, "common_average")]
        v1 = d.loc[(feat, s, "zca_whitened")]
        for dx, v, filled in [(-0.17, v0, False), (0.17, v1, True)]:
            ax.plot([i + dx, i + dx], [v.ci90_low, v.ci90_high], color=col, lw=S.LW_ERR, solid_capstyle="butt", zorder=2)
            ax.plot(i + dx, v.local_excess_r, mk, ms=S.MS_SESS, mfc=col if filled else "white", mec=col, mew=0.8, zorder=3)
        ax.plot([i - 0.17, i + 0.17], [v0.local_excess_r, v1.local_excess_r], color=col, lw=S.LW_PAIR, zorder=1)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(*ylim)
    ax.set_yticks(yt)
    S.minus(ax, "y")
    # session ticks, with a bracket grouping the three Indy sessions
    ax.set_xticks(xs)
    ax.set_xticklabels(["N", "L", "1", "2", "3"])
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.annotate("", xy=(xs[2] - 0.25, -4.3 / h), xytext=(xs[4] + 0.25, -4.3 / h), xycoords=("data", "axes fraction"),
                textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", color=S.RULE, lw=0.6))
    ax.text(xs[3], -4.9 / h, "Indy", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=S.FS_TICK,
            color=S.INK2)
    ax.spines["bottom"].set_visible(False)
    S.outward(ax, which=("left",))
    ax.set_title(name, fontsize=S.FS_LAB, color=S.INK, pad=3)
    if k == 0:
        ax.set_ylabel("Local excess (r),\n10-ms bins,\nfull session", linespacing=1.05)
S.title(fig, 1, 4.28, "Power excess survives whitening in all five sessions")
S.save(fig, HERE)
