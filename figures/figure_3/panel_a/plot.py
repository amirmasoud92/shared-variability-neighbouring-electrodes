"""Figure 3a: residual correlation of an example electrode with the other electrodes of the array, T5 and T11."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
maps = S.read_csv(HERE, "correlation_maps.csv")
seeds = S.read_csv(HERE, "example_electrode.csv").set_index("participant")
VMIN, VMAX = 0, 0.30

fig = S.figure_mm(52, 55)
cmap = S.SEQ_BLUE.copy()
cmap.set_bad("#ffffff")  # electrodes without a value
for k, p in enumerate(["T5", "T11"]):
    grid = maps[maps.participant == p].pivot(index="grid_y", columns="grid_x", values="residual_r").values
    ax = S.ax_mm(fig, 2 + k * 25, 16, 22, 22)
    ax.imshow(np.ma.masked_invalid(grid), origin="lower", cmap=cmap, vmin=VMIN, vmax=VMAX,
              extent=(-0.5, grid.shape[1] - 0.5, -0.5, grid.shape[0] - 0.5), interpolation="nearest")
    ax.set_xlim(-0.5, grid.shape[1] - 0.5)
    ax.set_ylim(-0.5, grid.shape[0] - 0.5)
    ax.set_aspect("equal")
    S.no_spine(ax)
    sx, sy = int(seeds.loc[p, "grid_x"]), int(seeds.loc[p, "grid_y"])
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:  # the four 0.4-mm neighbours outlined
        cx, cy = sx + dx, sy + dy
        if 0 <= cy < grid.shape[0] and 0 <= cx < grid.shape[1] and np.isfinite(grid[cy, cx]):
            ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc="none", ec=S.INK, lw=0.7, zorder=3))
    ax.plot(seeds.loc[p, "grid_x"], seeds.loc[p, "grid_y"], "o", ms=3.6, color=S.INK, mec="white", mew=0.5, zorder=4)
    ax.set_title(p, fontsize=S.FS_LAB, color=S.T11 if p == "T11" else S.INK, pad=2.5)

# colour bar
cax = S.ax_mm(fig, 4, 43.5, 44, 2.2)
cax.imshow(np.linspace(VMIN, VMAX, 256)[None, :], aspect="auto", cmap=S.SEQ_BLUE, extent=(VMIN, VMAX, 0, 1))
ticks = [0, 0.1, 0.2, 0.3]
cax.set_yticks([])
cax.set_xticks(ticks)
cax.set_xticklabels([f"{t:g}" for t in ticks])
for s in cax.spines.values():
    s.set_visible(False)
cax.tick_params(axis="x", length=2, pad=1.5)
cax.set_xlabel("Residual r with example electrode", labelpad=2)
S.title(fig, 1, 4.53, "Residual correlation\nwith one electrode")
S.save(fig, HERE)
