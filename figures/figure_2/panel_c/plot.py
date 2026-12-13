"""Figure 2c: 0.4 mm minus far contrast (Fisher z) in pair models (seven held-out participants)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
vals = S.read_csv(HERE, "participant_values.csv")
mci = S.read_csv(HERE, "mean_ci.csv")
conds = list(mci.condition)
wide = vals.pivot(index="participant", columns="condition", values="near_minus_far_z")[conds]
participants = list(dict.fromkeys(vals.participant))

fig = S.figure_mm(90, 48)
top = 10.5
ax = S.ax_mm(fig, 18, top, 70, 26)
S.refline(ax, 0)
xs = np.arange(len(conds))
for p in participants:
    ax.plot(xs, wide.loc[p].values, color=S.pcol(p), lw=S.LW_T11 if p == "T11" else S.LW_IND, marker="o",
            ms=S.MS_SMALL, mew=0, zorder=3 if p == "T11" else 2)
DX = 0.32  # mean and 95% t interval sit right of each category; a white halo where participant lines pass
halo = [patheffects.withStroke(linewidth=S.LW_CI + 2.6, foreground="white")]
for i, r in enumerate(mci.itertuples()):
    ax.plot([i + DX, i + DX], [r.ci95_low, r.ci95_high], color=S.INK, lw=S.LW_CI, solid_capstyle="butt", zorder=4,
            path_effects=halo)
    ax.plot(i + DX, r.mean, "o", ms=S.MS_MEAN, color=S.INK, mec="white", mew=1.0, zorder=5)
ax.set_xticks(xs)
ax.set_xticklabels(["Distance\nclasses", "+ electrode\neffects", "+ tuning\nsimilarity"], linespacing=1.05,
                   fontsize=S.FS_TICK)
ax.set_xlim(-0.3, len(conds) - 1 + DX + 0.25)
ax.set_ylim(-0.012, 0.1)
ax.set_yticks([0, 0.04, 0.08])
S.minus(ax, "y")
ax.set_ylabel("0.4 mm − far\n(Fisher z)", linespacing=1.05)
ax.tick_params(axis="x", length=0, pad=3)
ax.spines["bottom"].set_visible(False)
S.outward(ax, which=("left",))
# key: as panel b (grey T5-T10, plum T11, black mean and 95% t interval)
S.title(fig, 1, 4.53, "Survives electrode effects and tuning similarity")
S.save(fig, HERE)
