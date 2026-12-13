"""Electrode layouts: decoding performance of electrode subsets with and without close pairs.

Per array (active electrodes; arrays that qualify for the local excess, modeling.subspaces) and subset size
N in {16, 24, 32, 48} (N <= p), 5 draws of:
  random   N random electrodes;
  compact  the N electrodes nearest to a random seed electrode;
  checker  N random electrodes of one checkerboard colour (no pair 0.4 mm apart);
  stride2  N random electrodes on even rows and even columns (no pair closer than 0.8 mm);
  split    N/2 random electrodes of this array and N/2 of the other array (dual-array sessions).
Each subset is decoded (decoding.ridge, no common-mode removal) on real trials and on trials shuffled independently per
electrode within strata of 16 direction bins x 3 log-distance terciles (removes noise correlations, keeps tuning).
Analysis: per session and N, median dSNR over draws; log ratio to the random layout; noise component = real -
  shuffled. Electrode-equivalents: power-law fit log dSNR = a0 + b log N of the random layout (b > 0.05 required);
  the N at which it equals a layout's dSNR, as a percent change of N. The two-array split is also referred to each
  array's own random layout (better / worse array: higher / lower random-layout dSNR at the largest N), with the split
  dSNR pooled over both arrays' draws.
"""
import numpy as np
import pandas as pd

from decoding.ridge import cv_decode, dsnr
from feature_extraction.residuals import full_design
from modeling.subspaces import array_subspace_row

SIZES = [16, 24, 32, 48]
DRAWS = 5
LAYOUTS = ["checker", "stride2", "compact", "split"]


def shuffle_strata(S):
    b16 = np.floor((S["angle"] + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    ld = S["log_distance"]
    return b16 * 3 + np.searchsorted(np.quantile(ld, [1 / 3, 2 / 3]), ld)


def shuffle_within_strata(X, strata, rng, columns=None):
    """Copy of X with the selected columns permuted over trials within each stratum (stratum by stratum)."""
    Xs = X.copy()
    columns = range(X.shape[1]) if columns is None else columns
    for s in np.unique(strata):
        m = np.flatnonzero(strata == s)
        for j in columns:
            Xs[m, j] = X[rng.permutation(m), j]
    return Xs


def array_layout_rows(Xa, xy, Xo, S, strata, rng, sizes=SIZES, draws=DRAWS):
    """dSNR of every layout draw of one array; Xo: active-electrode trial features of the other array or None."""
    Lo, folds = S["label"], S["folds"]
    p = Xa.shape[1]
    g = xy.astype(int)
    checker = np.flatnonzero((g[:, 0] + g[:, 1]) % 2 == 0)
    stride = np.flatnonzero((g[:, 0] % 2 == 0) & (g[:, 1] % 2 == 0))
    D2 = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    Xs = shuffle_within_strata(Xa, strata, rng)
    rows = []
    for N in sizes:
        if N > p:
            continue
        for dr in range(draws):
            subs = {"random": rng.choice(p, N, replace=False)}
            seed = rng.integers(p); subs["compact"] = np.argsort(D2[seed])[:N]
            if len(checker) >= N:
                subs["checker"] = rng.choice(checker, N, replace=False)
            if len(stride) >= N:
                subs["stride2"] = rng.choice(stride, N, replace=False)
            for lay, idx in subs.items():
                for mode, XX in [("real", Xa), ("shuffled", Xs)]:
                    rows.append(dict(N=N, layout=lay, draw=dr, mode=mode, dsnr=dsnr(Lo, cv_decode(XX[:, idx], Lo, folds))))
            if Xo is not None and N % 2 == 0 and Xo.shape[1] >= N // 2:
                i1 = rng.choice(p, N // 2, replace=False); i2 = rng.choice(Xo.shape[1], N // 2, replace=False)
                Xso = shuffle_within_strata(Xo, strata, rng, columns=i2)
                for mode, A_, B_ in [("real", Xa, Xo), ("shuffled", Xs, Xso)]:
                    rows.append(dict(N=N, layout="split", draw=dr, mode=mode,
                                     dsnr=dsnr(Lo, cv_decode(np.hstack([A_[:, i1], B_[:, i2]]), Lo, folds))))
    return rows


def session_rows(S, X, xy, cov, rng):
    """Local-excess / pair-model rows and layout rows of one session, arrays in sorted order.

    X: {array: trial SBP (all electrodes)}; xy: {array: grid positions}; cov: trial covariates; rng: the published
    values used np.random.default_rng(post-implant day x 13 + 7).
    """
    Z1 = full_design(S["angle"], S["log_distance"], cov)
    strata = shuffle_strata(S)
    arrays = sorted(X)
    act = {a: np.flatnonzero(X[a].std(0) > 1e-9) for a in arrays}
    sub_rows, lay_rows = [], []
    for a in arrays:
        Xa = X[a][:, act[a]]
        row = array_subspace_row(Xa, xy[a][act[a]], S, Z1)
        if row is None:
            continue
        sub_rows.append(dict(array=a, **row))
        other = [b for b in arrays if b != a]
        Xo = X[other[0]][:, act[other[0]]] if other else None
        lay_rows += [dict(array=a, **r) for r in array_layout_rows(Xa, xy[a][act[a]], Xo, S, strata, rng)]
    return sub_rows, lay_rows


def layout_table(Y):
    """Median dSNR over draws per session, array, N, layout and mode (positive values), wide by layout."""
    Y = Y.groupby(["participant_id", "session_id", "array", "N", "layout", "mode"]).dsnr.median().reset_index()
    Y = Y[Y.dsnr > 0]
    return Y, Y.pivot_table(index=["participant_id", "session_id", "array", "N", "mode"], columns="layout",
                            values="dsnr").reset_index()


def log_ratio_to_random(Wd, lay, N):
    """Participant medians of the session-mean log dSNR ratio of a layout to random (real, shuffled, noise)."""
    sub = Wd[(Wd.N == N) & Wd[lay].notna() & Wd.random.notna()].copy()
    if sub.empty:
        return None
    sub["lr"] = np.log(sub[lay] / sub.random)
    ss = sub.groupby(["participant_id", "session_id", "mode"]).lr.mean().unstack("mode")
    ss["noise"] = ss.real - ss.shuffled
    return ss.groupby("participant_id").median()


def power_law(Ns, rnd, min_exponent=0.05):
    """Exponent and intercept of log dSNR on log N of the random layout, or None."""
    if len(Ns) < 3 or np.any(~np.isfinite(rnd)):
        return None
    b, a0 = np.polyfit(np.log(Ns), np.log(rnd), 1)
    return None if b <= min_exponent else (b, a0)


def electrode_equivalents(Wd, layouts=LAYOUTS):
    """Percent change of N at which the random layout equals each layout's dSNR, per session, array, mode, N."""
    ee = []
    for (p, s, a, mode), g in Wd.groupby(["participant_id", "session_id", "array", "mode"]):
        g = g.sort_values("N")
        fit = power_law(g.N.values.astype(float), g.random.values)
        if fit is None:
            continue
        bslope, a0 = fit
        for lay in layouts:
            if lay not in g:
                continue
            for N, v in zip(g.N, g[lay]):
                if not np.isfinite(v) or v <= 0:
                    continue
                neq = float(np.exp((np.log(v) - a0) / bslope))
                ee.append(dict(participant_id=p, session_id=s, array=a, mode=mode, layout=lay, N=N, pct=100 * (neq - N) / N))
    return pd.DataFrame(ee)


def equivalents_summary(EE, lay):
    """Participant medians of session-mean percent changes (real, shuffled, noise)."""
    sv = EE[EE.layout == lay].groupby(["participant_id", "session_id", "mode"]).pct.mean().unstack("mode")
    sv["noise"] = sv.real - sv.shuffled
    return sv.groupby("participant_id").median()


def split_vs_each_array(Y_all):
    """Two-array split against the better and the worse array's own random layout.

    Y_all: layout rows of two-array sessions. Returns participant medians (real, shuffled, noise) for 'better' and
    'worse', and the per-session ratio of random-layout dSNR (better / worse) at the largest N.
    """
    Y, Wd = layout_table(Y_all)
    Yp = (Y[Y.layout == "split"].groupby(["participant_id", "session_id", "N", "mode"]).dsnr.median()
          .rename("split_pooled").reset_index())
    Wd = Wd.merge(Yp, on=["participant_id", "session_id", "N", "mode"], how="left")
    ee = []
    for (p, s, a, mode), g in Wd.groupby(["participant_id", "session_id", "array", "mode"]):
        g = g.sort_values("N"); rnd = g.random.values
        fit = power_law(g.N.values.astype(float), rnd)
        if fit is None:
            continue
        b, a0 = fit
        for N, v, vp, r in zip(g.N, g["split"], g["split_pooled"], g.random):
            if np.isfinite(v) and v > 0:
                ee.append(dict(participant_id=p, session_id=s, array=a, mode=mode, N=N, rnd=r, Nmax_rnd=rnd[-1],
                               pct_pooled=100 * (float(np.exp((np.log(vp) - a0) / b)) - N) / N
                               if np.isfinite(vp) and vp > 0 else np.nan))
    EE = pd.DataFrame(ee)
    ref = EE[EE["mode"] == "real"].groupby(["session_id", "array"]).Nmax_rnd.first().reset_index()
    best = ref.loc[ref.groupby("session_id").Nmax_rnd.idxmax(), ["session_id", "array"]].assign(rank="better")
    worst = ref.loc[ref.groupby("session_id").Nmax_rnd.idxmin(), ["session_id", "array"]].assign(rank="worse")
    EE = EE.merge(pd.concat([best, worst]), on=["session_id", "array"])
    out = {}
    for rk in ["better", "worse"]:
        sv = EE[EE["rank"] == rk].groupby(["participant_id", "session_id", "mode"]).pct_pooled.mean().unstack("mode")
        sv["noise"] = sv.real - sv.shuffled
        out[rk] = sv.groupby("participant_id").median()
    g2 = EE[(EE["mode"] == "real")].groupby(["participant_id", "session_id", "rank"]).Nmax_rnd.first().unstack("rank")
    out["ratio"] = (g2.better / g2.worse).groupby("participant_id").median()
    return out
