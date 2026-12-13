"""Figure 4d: fit-free noise component of the compact layout (ln dSNR ratio to random, real minus shuffled) against N."""
import os
import sys

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
vals = S.read_csv(HERE, "participant_values.csv")
mci = S.read_csv(HERE, "mean_ci.csv")
NS = list(mci.n_electrodes)

fig = S.figure_mm(89, 53)
ax = S.ax_mm(fig, 29, 12, 58, 31.5)
S.refline(ax, 0)
for r in mci.itertuples():
    N = r.n_electrodes
    for v in vals[vals.n_electrodes == N].itertuples():
        ax.plot(N - 1.3, v.noise_component_ln_ratio, "o", ms=S.MS_SMALL, color=S.pcol(v.participant), mew=0,
                zorder=3 if v.participant == "T11" else 2)
    ax.plot([N + 1.3] * 2, [r.ci95_low, r.ci95_high], color=S.INK, lw=S.LW_CI, solid_capstyle="butt", zorder=4)
    ax.plot(N + 1.3, r.mean, "o", ms=S.MS_MEAN, color=S.INK, mec="white", mew=0.6, zorder=5)
ax.set_xlim(11, 53)
ax.set_xticks(NS)
ax.set_ylim(-0.05, 0.04)
ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])
S.minus(ax, "y")
ax.set_xlabel("Electrodes in the layout (N)")
ax.set_ylabel("Noise component\n(ln dSNR ratio,\nreal − shuffled)", linespacing=1.05)
S.outward(ax)
S.title(fig, 1, 4.28, "Without the fit, the noise component is\nnot distinguishable from zero")
S.save(fig, HERE)
