"""Figure 4c: noise component (real minus shuffled) of the electrode-equivalent, by layout."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
vals = S.read_csv(HERE, "participant_values.csv")
mci = S.read_csv(HERE, "mean_ci.csv").set_index("layout")
layouts = ["compact", "checkerboard", "stride2"]

fig = S.figure_mm(64, 54)
ax = S.ax_mm(fig, 19, 11.5, 42, 32)
S.refline(ax, 0)
for i, lay in enumerate(layouts):
    v = vals[vals.layout == lay]
    jit = np.linspace(-0.14, 0.14, len(v))  # horizontal spread of the participant points
    for j, r in enumerate(v.itertuples()):
        ax.plot(i - 0.12 + jit[j] * 0.6, r.noise_component_pct, "o", ms=S.MS_PT, color=S.pcol(r.participant), mew=0,
                zorder=3 if r.participant == "T11" else 2)
    m = mci.loc[lay]
    ax.plot([i + 0.2] * 2, [m.ci95_low, m.ci95_high], color=S.INK, lw=S.LW_CI, solid_capstyle="butt", zorder=4)
    ax.plot(i + 0.2, m.mean_pct, "o", ms=S.MS_MEAN, color=S.INK, mec="white", mew=0.6, zorder=5)
ax.set_xticks(range(3))
ax.set_xticklabels(["Compact", "Checker-\nboard", "Stride 2"], linespacing=1.05)
ax.tick_params(axis="x", length=0, pad=3)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-8, 13)
ax.set_yticks([-5, 0, 5, 10])
S.minus(ax, "y")
ax.set_ylabel("Noise component\n(real − shuffled, %)", linespacing=1.05)
S.outward(ax, which=("left",))
S.title(fig, 1, 4.53, "Noise component by layout")
S.save(fig, HERE)
