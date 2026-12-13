"""Figure 3b: variance share of the leading principal component per session, with participant medians."""
import os
import sys

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
sess = S.read_csv(HERE, "session_shares.csv")
med = S.read_csv(HERE, "participant_medians.csv")  # rows in plotting order (ascending median)
order = list(med.participant)

fig = S.figure_mm(107, 55)
ax = S.ax_mm(fig, 17, 11, 86, 36)
for i, r in enumerate(med.itertuples()):
    p = r.participant
    s = sess[sess.participant == p]
    # x_jitter: horizontal display offset of each session point
    ax.plot(i + s.x_jitter.values, s.pc1_share.values, "o", ms=1.4, color=S.pcol(p), alpha=0.45 if p == "T11" else 0.65,
            mew=0, zorder=2)
    ax.plot([i - 0.32, i + 0.32], [r.median_pc1_share] * 2, color=S.T11 if p == "T11" else S.INK, lw=S.LW_MEAN,
            solid_capstyle="butt", zorder=3)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, fontsize=S.FS_TICK)
for tl in ax.get_xticklabels():
    if tl.get_text() == "T11":
        tl.set_color(S.T11)
ax.tick_params(axis="x", length=0, pad=2.5)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("Variance share of the\nleading component", linespacing=1.05)
S.outward(ax, which=("left",))
S.title(fig, 1, 4.28, "Leading component larger in T11")
S.save(fig, HERE)
