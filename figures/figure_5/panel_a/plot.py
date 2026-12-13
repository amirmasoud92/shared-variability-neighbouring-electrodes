"""Figure 5a: local excess of grasp-trial residuals in monkeys N and L (power, -3 sigma and -4.5 sigma counts)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
d = S.read_csv(HERE, "grasp_local_excess.csv").set_index(["monkey", "feature"])
feats = [("power", "Power"), ("count_3sigma", "−3σ\ncount"), ("count_4p5sigma", "−4.5σ\ncount")]

fig = S.figure_mm(48, 48)
ax = S.ax_mm(fig, 15, 13, 28, 26)
S.refline(ax, 0)
for k, mk in enumerate(["N", "L"]):
    for i, (f, _) in enumerate(feats):
        v = d.loc[(mk, f)]
        x = i + (k - 0.5) * 0.30
        ax.plot([x, x], [v.ci90_low, v.ci90_high], color=S.MONKEY[mk], lw=S.LW_ERR, solid_capstyle="butt")
        ax.plot(x, v.local_excess_r, "o", ms=S.MS_SESS, color=S.MONKEY[mk], mec="white", mew=0.4)
ax.set_xticks(range(len(feats)))
ax.set_xticklabels([lab for _, lab in feats], linespacing=1.05, fontsize=S.FS_TICK)
ax.tick_params(axis="x", length=0, pad=3)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(-0.5, len(feats) - 0.5)
ax.set_ylim(0, 0.2)
ax.set_yticks([0, 0.1, 0.2])
ax.set_ylabel("Local excess (r),\ngrasp trials", linespacing=1.05)
S.outward(ax, which=("left",))
ax.text(2.3, d.loc[("N", "count_4p5sigma"), "local_excess_r"] + 0.022, "N", color=S.TXT_MONKEY["N"], fontsize=S.FS_LAB,
        fontweight="bold", va="center")
ax.text(2.3, d.loc[("L", "count_4p5sigma"), "local_excess_r"] - 0.022, "L", color=S.TXT_MONKEY["L"], fontsize=S.FS_LAB,
        fontweight="bold", va="center")
S.title(fig, 1, 4.28, "Gradient present in\ngrasp-trial residuals")
S.save(fig, HERE)
