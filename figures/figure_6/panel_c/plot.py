"""Figure 6c: connector-bank maps of the arrays of monkeys N and L (left) and local excess of 10-ms power over all,
same-bank and different-bank pairs and on interior electrodes (right; full session, 90% 30-s block-bootstrap
intervals)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
emap = S.read_csv(HERE, "electrode_map.csv")
res = S.read_csv(HERE, "bank_interior.csv").set_index(["monkey", "pair_set", "reference"])
MS_BANK = 3.6


def bank_map(ax, m):
    """Electrodes on the 0.4-mm grid: tiles shaded by connector bank, bank borders, interior filled, edge open."""
    occ = {(r.grid_x, r.grid_y): r.connector_bank for r in m.itertuples()}
    for (gx, gy), bk in occ.items():
        ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, fc=S.BANK_TINT[bk], ec="none", zorder=0))
    for (gx, gy), bk in occ.items():
        for dx, dy, seg in [(1, 0, ((gx + 0.5, gy - 0.5), (gx + 0.5, gy + 0.5))),
                            (0, 1, ((gx - 0.5, gy + 0.5), (gx + 0.5, gy + 0.5)))]:
            nb = occ.get((gx + dx, gy + dy))
            if nb is not None and nb != bk:
                ax.plot(*zip(*seg), color=S.INK, lw=0.9, solid_capstyle="projecting", zorder=1)
    inter = m.interior.values.astype(bool)
    ax.plot(m.grid_x.values[inter], m.grid_y.values[inter], "o", ms=MS_BANK, color=S.INK, mew=0, zorder=2)
    ax.plot(m.grid_x.values[~inter], m.grid_y.values[~inter], "o", ms=MS_BANK, mfc="white", mec=S.INK, mew=0.6, zorder=2)
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(-0.6, 9.6)
    ax.set_aspect("equal")
    S.no_spine(ax)


fig = S.figure_mm(150, 57)
kc = S.ax_mm(fig, 90, 8, 58, 5)  # open and filled markers, as in panels a and b
kc.set_xlim(0, 58)
kc.set_ylim(0, 5)
kc.axis("off")
S.key_row(kc, [(2.0, False, "Common average"), (33.0, True, "ZCA whitened")], 2.5)

# ---- left: connector-bank maps
for k, mk in enumerate(["N", "L"]):
    ax = S.ax_mm(fig, 2 + k * 29, 13.5, 26, 26)
    bank_map(ax, emap[emap.monkey == mk])
    ax.set_title(f"Monkey {mk}", fontsize=S.FS_LAB, color=S.TXT_MONKEY[mk], fontweight="bold", pad=2.5)
    if k == 0:  # scale bar: 5 grid pitches of 0.4 mm
        ax.plot([-0.5, 4.5], [-1.4, -1.4], color=S.INK, lw=0.8, solid_capstyle="butt", clip_on=False)
        ax.text(2.0, -1.9, "2 mm", ha="center", va="top", fontsize=S.FS_TICK, color=S.INK2)
kx = S.ax_mm(fig, 0, 43, 64, 12)
kx.set_xlim(0, 64)
kx.set_ylim(0, 12)
kx.axis("off")
kx.plot(35.5, 9.5, "o", ms=MS_BANK, color=S.INK, mew=0)
kx.text(37.6, 9.5, "Interior", fontsize=S.FS_TICK, color=S.INK2, va="center")
kx.plot(51.0, 9.5, "o", ms=MS_BANK, mfc="white", mec=S.INK, mew=0.6)
kx.text(53.1, 9.5, "Edge", fontsize=S.FS_TICK, color=S.INK2, va="center")
for i, b in enumerate([1, 2, 3]):
    kx.add_patch(Rectangle((2.3 + i * 20.0, 1.3), 2.8, 2.8, fc=S.BANK_TINT[b], ec=S.RULE, lw=0.4))
    kx.text(6.4 + i * 20.0, 2.7, f"Bank {b}", fontsize=S.FS_TICK, color=S.INK2, va="center")

# ---- right: local excess by pair set
c = S.ax_mm(fig, 90, 15.5, 58, 31)
S.refline(c, 0)
sets = [("all_pairs", "All pairs"), ("same_bank", "Same\nbank"), ("different_banks", "Different\nbanks"),
        ("interior_electrodes", "Interior\nelectrodes")]
for k, mk in enumerate(["N", "L"]):
    col = S.MONKEY[mk]
    for i, (ps, _) in enumerate(sets):
        x0, pts = i + (k - 0.5) * 0.40, []
        for dx, ref, filled in [(-0.07, "common_average", False), (0.07, "zca_whitened", True)]:
            v = res.loc[(mk, ps, ref)]
            x = x0 + dx
            c.plot([x, x], [v.ci90_low, v.ci90_high], color=col, lw=S.LW_ERR, solid_capstyle="butt", zorder=2)
            c.plot(x, v.local_excess_r, "o", ms=S.MS_SESS, mfc=col if filled else "white", mec=col, mew=0.8, zorder=3)
            pts.append((x, v.local_excess_r))
        c.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=S.LW_PAIR, zorder=2)
c.set_xticks(range(len(sets)))
c.set_xticklabels([lab for _, lab in sets], linespacing=1.05)
c.tick_params(axis="x", length=0, pad=3)
c.spines["bottom"].set_visible(False)
c.set_xlim(-0.5, len(sets) - 0.5)
c.set_ylim(0, 0.19)
c.set_yticks([0, 0.05, 0.1, 0.15])
c.set_ylabel("Local excess (r),\n10-ms power, full session", linespacing=1.05)
S.outward(c, which=("left",))
# monkey labels beside their interior-electrode pairs: N to the left of its pair, L to the right of its pair
c.text(2.64, res.loc[("N", "interior_electrodes", "common_average"), "local_excess_r"], "N", color=S.TXT_MONKEY["N"],
       fontsize=S.FS_LAB, fontweight="bold", va="center", ha="right")
c.text(3.36, res.loc[("L", "interior_electrodes", "zca_whitened"), "local_excess_r"], "L", color=S.TXT_MONKEY["L"],
       fontsize=S.FS_LAB, fontweight="bold", va="center")
S.title(fig, 1, 4.53, "Present across banks and on interior electrodes")
S.save(fig, HERE)
