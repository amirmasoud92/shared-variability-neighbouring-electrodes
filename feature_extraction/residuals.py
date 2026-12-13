"""Residual variability of the trial features: tuning and covariate models, cross-fitting.

Each electrode's residual is its trial feature minus the prediction of a tuning model:
  full model (cross-fitted): direction harmonics 1-6 crossed with log onset distance (26 columns: 1, log d, and
      cos(k a), sin(k a), cos(k a) log d, sin(k a) log d for k = 1..6) plus the four trial covariates; fitted by least
      squares on the other folds and applied to each left-out fold;
  cosine model (in-sample): 1, the label (unit vector) and log d;
  16-bin model (in-sample): means of 16 direction bins removed, then regression on 1, log d and the covariates.
Added-harmonic test: 0.3 cos(3 theta - 2 pi x / 10) (block-normalised units) added to every bin of every trial of the
electrode at grid column x, theta = the trial's onset direction.
"""
import numpy as np

from utils.release_utils import blockwise_normalize_features


def fourier_basis(ang, ld):
    cols = [np.ones_like(ang), ld]
    for k in range(1, 7):
        cols += [np.cos(k * ang), np.sin(k * ang), np.cos(k * ang) * ld, np.sin(k * ang) * ld]
    return np.column_stack(cols)


def full_design(ang, ld, cov):
    return np.column_stack([fourier_basis(ang, ld), cov])


def cosine_design(label, ld):
    return np.column_stack([np.ones(len(ld)), label, ld])


def corr_mat(A, B=None):
    """Pearson correlation matrix of the columns of A (or between the columns of A and B)."""
    A = (A - A.mean(0)) / A.std(0)
    if B is None:
        return A.T @ A / len(A)
    B = (B - B.mean(0)) / B.std(0)
    return A.T @ B / len(A)


def cosine_residuals(X, label, ld):
    Z0 = cosine_design(label, ld)
    return X - Z0 @ np.linalg.lstsq(Z0, X, rcond=None)[0]


def crossfit_residuals(X, Z, folds):
    """Residuals of X on design Z, fitted on the training folds and removed on each left-out fold."""
    n = len(X)
    out = np.empty_like(X)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        beta = np.linalg.lstsq(Z[tr], X[tr], rcond=None)[0]
        out[te] = X[te] - Z[te] @ beta
    return out


def bin16_residuals(X, ang, ld, cov):
    b16 = np.floor((ang + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    Z2 = np.column_stack([np.ones(len(ld)), ld, cov])
    Xb = X.copy()
    for b in np.unique(b16):
        m = b16 == b; Xb[m] -= Xb[m].mean(0)
    return Xb - Z2 @ np.linalg.lstsq(Z2, Xb, rcond=None)[0]


def residual_versions(X, S, cov):
    """Cosine (V0), full (V1) and 16-bin (V2) residuals of trial features X (trials x electrodes) of session S."""
    ang, ld = S["angle"], S["log_distance"]
    return {"V0": cosine_residuals(X, S["label"], ld),
            "V1": crossfit_residuals(X, full_design(ang, ld, cov), S["folds"]),
            "V2": bin16_residuals(X, ang, ld, cov)}


def harmonic_array_feature(S, array, feature, amp=0.3):
    """Drop-in replacement of preprocessing.braingate_sessions.array_feature for the added-harmonic test."""
    return add_harmonic_tuning(blockwise_normalize_features(S["data"], array, feature), S, array, amp).astype(np.float32)


def add_harmonic_tuning(F, S, array, amp=0.3):
    """Block-normalised features F (bins x electrodes) of one array with an added third-harmonic tuning."""
    F = F.astype(np.float64)
    d = S["data"]
    cur = np.asarray(d["cursor_position"], float)[:, :2]; tgt = np.asarray(d["target_position"], float)[:, :2]
    err = tgt - cur
    ep = np.column_stack([d["trials"]["trial_start_index"], d["trials"]["trial_end_index"]]).astype(int)
    ref = S["ref"]
    x = np.asarray(S["electrodes"]["x"], float)[S["electrode_array"] == array]
    T = F.shape[0]
    for s, e in ep:
        if s + ref >= T:
            continue
        v = err[s + ref]
        th = np.arctan2(v[1], v[0])
        if np.isfinite(th):
            F[s:min(e, T)] += amp * np.cos(3 * th - 2 * np.pi * x / 10)[None]
    return F
