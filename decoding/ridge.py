"""Cross-validated linear decoding of the onset label and the decoder-level shared error.

Decoder: ridge regression of the label (unit vector, 2 columns) on trial features, penalty LAM x trace(G) / p
  (G = centred Gram matrix of the training trials), trained on the training folds; the prediction of each left-out
  fold is calibrated by the training-fold regression of the in-sample prediction on [1, label]. Optional common-mode
  removal: each channel regressed on the mean over the set's channels (coefficients from the training folds).
dSNR: gain a = <label, D> / <label, label> divided by the mean over the two axes of the robust SD (1.4826 x MAD) of
  the error D - a label.
Shared error between two decoders: the gain-normalised error (D - a label) / a projected on the direction
  perpendicular to the label (tangential error), then
  bins8    per-direction-bin (8 bins) means removed and log onset distance partialled out (in-sample);
  fourier  cross-fitted regression on the direction harmonics x log distance basis removed;
  null32   fourier, with the second decoder's errors permuted within 32 direction bins;
  and the correlation (and covariance) of the two decoders' tangential errors over trials.
Sets: within = two disjoint random 48-electrode halves of one array; cross = 48 random electrodes from each array.
  Interleaved halves: the two colours of the electrode checkerboard, or the halves of the grid split at the median
  column or row, subsampled to a common size (>= 10 electrodes); cross-array halves of the same size.
"""
import numpy as np

from feature_extraction.residuals import fourier_basis

LAM = 1e-1
N_HALF = 48
NBIN = 8


def cv_decode(X, U, folds, common_mode=False):
    D = np.full_like(U, np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(len(U)), te)
        Xtr, Xte = X[tr], X[te]
        if common_mode:
            m_tr, m_te = Xtr.mean(1, keepdims=True), Xte.mean(1, keepdims=True)
            mc = m_tr - m_tr.mean()
            beta = ((Xtr - Xtr.mean(0)) * mc).sum(0) / (mc ** 2).sum()
            Xtr = Xtr - m_tr * beta; Xte = Xte - m_te * beta
        mu = Xtr.mean(0); Xc = Xtr - mu; um = U[tr].mean(0)
        G = Xc.T @ Xc
        W = np.linalg.solve(G + LAM * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ (U[tr] - um))
        P = Xc @ W + um
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), U[tr]]), P, rcond=None)
        D[te] = ((Xte - mu) @ W + um - coef[0]) @ np.linalg.pinv(coef[1:])
    return D


def dsnr(U, D):
    a = float((U * D).sum() / (U * U).sum()); r = D - a * U
    return a / np.mean([1.4826 * np.median(np.abs(r[:, j] - np.median(r[:, j]))) for j in range(2)])


def resid(U, D):
    """Gain and gain-normalised error."""
    a = float((U * D).sum() / (U * U).sum())
    return a, (D - a * U) / a


def tangential(U, R, bins, cov=None):
    """Tangential error with per-direction-bin means removed and covariates partialled out (in-sample)."""
    perp = np.column_stack([-U[:, 1], U[:, 0]])
    t = (R * perp).sum(1)
    for b in np.unique(bins):
        t[bins == b] -= t[bins == b].mean()
    if cov is not None:
        Z = np.column_stack([np.ones(len(t)), cov])
        t = t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]
    return t


def tangential_crossfit(U, D, basis, folds):
    """Tangential error with the basis regression (fitted on training folds) removed from each left-out fold."""
    _, R = resid(U, D)
    perp = np.column_stack([-U[:, 1], U[:, 0]])
    t = (R * perp).sum(1); out = np.empty(len(t))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(t)), te)
        beta = np.linalg.lstsq(basis[tr], t[tr], rcond=None)[0]; out[te] = t[te] - basis[te] @ beta
    return out


def c(x, y):
    return float(np.cov(x, y)[0, 1])


def corr(t1, t2):
    return c(t1, t2) / np.sqrt(t1.var() * t2.var())


def direction_bins(ang, nbin):
    return np.floor((ang + np.pi) / (2 * np.pi) * nbin).astype(int) % nbin


def interleaved_halves_rows(sbp, xy, S, rng, n_draws=5, min_half=10):
    """Correlation of the shared tangential error (fourier control) between interleaved (checkerboard) halves,
    column and row halves of one array, and equal-size halves of the two arrays (dual-array sessions).

    sbp: {array: trial SBP (trials x electrodes)}; xy: {array: grid positions}; rng: the published values used
    np.random.default_rng(post-implant day + 991).
    """
    Lo, folds = S["label"], S["folds"]
    Bf = fourier_basis(S["angle"], S["log_distance"])
    arrays = sorted(sbp)
    act = {a: sbp[a].std(0) > 1e-9 for a in arrays}

    def t_v1(D):
        return tangential_crossfit(Lo, D, Bf, folds)

    rows = []
    for a in arrays:
        act_ = np.flatnonzero(act[a]); g = xy[a][act_]
        splits = {"checker": (g[:, 0] + g[:, 1]) % 2 == 0, "cols": g[:, 0] < np.median(g[:, 0]),
                  "rows": g[:, 1] < np.median(g[:, 1])}
        nmin = min(min(s.sum(), (~s).sum()) for s in splits.values())
        if nmin < min_half:
            continue
        for dr in range(n_draws):
            for sn, s in splits.items():
                i1 = rng.choice(act_[s], nmin, replace=False); i2 = rng.choice(act_[~s], nmin, replace=False)
                t1 = t_v1(cv_decode(sbp[a][:, i1], Lo, folds, True)); t2 = t_v1(cv_decode(sbp[a][:, i2], Lo, folds, True))
                rows.append(dict(array=a, split=sn, draw=dr, n_half=int(nmin), corr=corr(t1, t2)))
            if len(arrays) == 2:
                o = [b for b in arrays if b != a][0]
                i1 = rng.choice(act_, nmin, replace=False); i2 = rng.choice(np.flatnonzero(act[o]), nmin, replace=False)
                t1 = t_v1(cv_decode(sbp[a][:, i1], Lo, folds, True)); t2 = t_v1(cv_decode(sbp[o][:, i2], Lo, folds, True))
                rows.append(dict(array=a, split="cross", draw=dr, n_half=int(nmin), corr=corr(t1, t2)))
    return rows


def within_cross_rows(sbp, sbp_sync, S, rng, n_draws=10, n_draws_sync=5, n=N_HALF):
    """Shared tangential error of within-array and cross-array 48-electrode sets (dual-array sessions): bins8,
    fourier and null32 controls on all bins, then bins8 on synchronous-event-excluded window means ('sync').

    sbp, sbp_sync: {array: trial SBP} with all bins and with synchronous bins excluded
    (statistical_analysis.synchronous_events.window_means); rng: the published values used
    np.random.default_rng(post-implant day + 77). The null32 permutations draw from the same generator.
    """
    Lo, folds, ang, ld = S["label"], S["folds"], S["angle"], S["log_distance"]
    bins = direction_bins(ang, NBIN); bins32 = direction_bins(ang, 32)
    cov0 = ld[:, None]
    Bf = fourier_basis(ang, ld)
    arrays = sorted(sbp)
    if len(arrays) != 2:
        return []
    act = {a: sbp[a].std(0) > 1e-9 for a in arrays}

    def t_bins8(D):
        _, R = resid(Lo, D)
        return tangential(Lo, R, bins, cov0)

    def shuffle32(t):
        t = t.copy()
        for b in np.unique(bins32):
            ix = np.flatnonzero(bins32 == b); t[ix] = t[rng.permutation(ix)]
        return t

    rows = []

    def emit(kind, ctrl, t1, t2, draw):
        rows.append(dict(pair_type=kind, control=ctrl, draw=draw, cov=c(t1, t2), corr=corr(t1, t2)))

    A, B = arrays
    for src, nd, tag in [(sbp, n_draws, ""), (sbp_sync, n_draws_sync, "sync")]:
        for dr in range(nd):
            for kd in ["within_" + A, "within_" + B, "cross"]:
                if kd == "cross":
                    s1 = rng.choice(np.flatnonzero(act[A]), n, replace=False)
                    s2 = rng.choice(np.flatnonzero(act[B]), n, replace=False); a1, a2 = A, B
                else:
                    arr = kd.split("_", 1)[1]; pm = rng.permutation(np.flatnonzero(act[arr]))
                    s1, s2, a1, a2 = pm[:n], pm[n:2 * n], arr, arr
                D1 = cv_decode(src[a1][:, s1], Lo, folds, True); D2 = cv_decode(src[a2][:, s2], Lo, folds, True)
                if tag == "sync":
                    emit(kd, "sync", t_bins8(D1), t_bins8(D2), dr)
                    continue
                emit(kd, "bins8", t_bins8(D1), t_bins8(D2), dr)
                f1 = tangential_crossfit(Lo, D1, Bf, folds); f2 = tangential_crossfit(Lo, D2, Bf, folds)
                emit(kd, "fourier", f1, f2, dr); emit(kd, "null32", f1, shuffle32(f2), dr)
    return rows
