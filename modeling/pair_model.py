"""Pair model of residual correlations, identifier-adjacency tests and persistence of node and edge terms.

Pair model: Fisher z_ij = a_i + a_j + sum_k lambda_k [class_ij = k] (+ c sim_ij) + e_ij, least squares, with exact
  inter-electrode distance classes below 2.4 mm (CLASSES; tolerance 0.004 mm) and one class for pairs >= 2.4 mm.
  Contrast: lambda(0.4 mm) - lambda(>= 2.4 mm), without electrode effects (lam_z), with electrode effects a_i
  (lam_node) and with electrode effects plus the cosine similarity of the two electrodes' tuning vectors (lam_node_sim).
Identifier adjacency (|id_i - id_j| = 1) on Fisher z given exact-distance class (class means removed):
  dyadic  z test with the node-clustered dyadic-robust variance (Aronow, Samii & Assenova 2015): meat = sum over
          electrodes m of S_m^2 minus sum over pairs of (x e)^2, S_m = sum of x e over the pairs that contain m;
  strat   permutation of the adjacency labels within exact-distance classes (500);
  placebo both tests with adjacency from randomly relabelled identifiers (20 placebos, 100 permutations each).
Persistence (participant-array with >= 6 sessions): per session z_ij = class mean(d_ij) + a_i + a_j + e_ij; node effects
  and edge residuals averaged over the first and the second half of the sessions (by implant day); Spearman
  correlation between halves and cross-half covariance of edge residuals at 0.4 mm and >= 2.4 mm.
"""
import numpy as np
import pandas as pd
from scipy import stats

CLASSES = [0.4, 0.566, 0.8, 0.894, 1.131, 1.2, 1.265, 1.442, 1.6, 1.649, 1.697, 1.789, 2.0]  # mm, < 2.4 mm
PITCH_MM = 0.4


def dist_classes(xy):
    """Pairs (upper triangle), distances in mm (xy in grid units) and class index (-1: none; len(CLASSES): far)."""
    iu = np.triu_indices(len(xy), 1)
    d = np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1) * PITCH_MM, 3)
    cls = np.full(len(d), -1)
    for k, v in enumerate(CLASSES):
        cls[np.isclose(d, v, atol=0.004)] = k
    cls[d >= 2.4 - 1e-6] = len(CLASSES)
    return iu, d, cls


def class_fit(y, cls, extra=None, node=None, p=None, iu=None):
    """OLS of pair values on class dummies (+ extra regressors, + electrode effects). Returns lambda(0.4) - lambda(far)
    and the coefficients of the extra regressors."""
    ok = cls >= 0
    K = len(CLASSES) + 1
    Z = np.column_stack([(cls[ok] == k).astype(float) for k in range(K)])
    if extra is not None:
        Z = np.column_stack([Z] + [e[ok] for e in extra])
    if node is not None:  # electrode effects, first electrode dropped (absorbed by the class dummies)
        A = np.zeros((ok.sum(), p))
        A[np.arange(ok.sum()), iu[0][ok]] = 1; A[np.arange(ok.sum()), iu[1][ok]] = 1
        Z = np.column_stack([Z, A[:, 1:]])
    b = np.linalg.lstsq(Z, y[ok], rcond=None)[0]
    return b[0] - b[K - 1], (b[K:K + len(extra)] if extra is not None else None)


def tuning_similarity(M, iu):
    """Cosine similarity of the tuning vectors (rows of M) of each pair."""
    mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return (mn @ mn.T)[iu]


def pair_model_contrasts(cv, cls, sim, p, iu):
    """lam_z, lam_node, lam_node_sim of pair correlations cv."""
    z = np.arctanh(np.clip(cv, -0.999, 0.999))
    lam_node, _ = class_fit(z, cls, node=True, p=p, iu=iu)
    lam_node_sim, _ = class_fit(z, cls, extra=[sim], node=True, p=p, iu=iu)
    lam_z, _ = class_fit(z, cls)
    return dict(lam_z=lam_z, lam_node=lam_node, lam_node_sim=lam_node_sim)


def adjacency_tests(i, j, d, zz, adj, rng, nperm=500):
    """Adjacency coefficient, dyadic-robust p and stratified-permutation p."""
    ok = np.isfinite(zz)
    i, j, d, zz, adj = i[ok], j[ok], d[ok], zz[ok], adj[ok].astype(float)
    cls = np.unique(d, return_inverse=True)[1]
    cm_z = np.bincount(cls, zz) / np.bincount(cls); cm_a = np.bincount(cls, adj) / np.bincount(cls)
    zr = zz - cm_z[cls]; ar = adj - cm_a[cls]
    den = (ar ** 2).sum()
    if den <= 0:
        return np.nan, np.nan, np.nan
    b = (ar * zr).sum() / den
    xe = ar * (zr - b * ar)
    nodes = np.unique(np.r_[i, j]); pos = {v: k for k, v in enumerate(nodes)}
    S = np.zeros(len(nodes))
    np.add.at(S, np.vectorize(pos.get)(i), xe); np.add.at(S, np.vectorize(pos.get)(j), xe)
    meat = (S ** 2).sum() - (xe ** 2).sum()
    se = np.sqrt(max(meat, 1e-30)) / den
    p_dy = 2 * stats.norm.sf(abs(b / se))
    order = np.argsort(cls, kind="stable"); bounds = np.flatnonzero(np.diff(cls[order])) + 1
    groups = np.split(order, bounds)
    bp = np.empty(nperm)
    for t in range(nperm):
        ap = adj.copy()
        for g in groups:
            ap[g] = adj[rng.permutation(g)]
        bp[t] = ((ap - cm_a[cls]) * zr).sum() / den
    p_st = (np.sum(np.abs(bp) >= abs(b)) + 1) / (nperm + 1)
    return b, p_dy, p_st


def adjacency_with_placebos(i, j, d, zz, rng, n_placebo=20, nperm=500, nperm_placebo=100):
    """True-identifier tests and the placebo rejection rates (alpha 0.05) of one session-array.
    rng: one generator shared over all session-arrays (the published values used np.random.default_rng(41))."""
    b, pdy, pst = adjacency_tests(i, j, d, zz, np.abs(i - j) == 1, rng, nperm)
    plc = []
    ids = np.unique(np.r_[i, j])
    for _ in range(n_placebo):
        mp = dict(zip(ids, rng.permutation(ids)))
        pi = np.vectorize(mp.get)(i); pj = np.vectorize(mp.get)(j)
        plc.append(adjacency_tests(i, j, d, zz, np.abs(pi - pj) == 1, rng, nperm_placebo)[1:])
    plc = np.array(plc)
    return dict(beta=b, p_dyadic=pdy, p_strat=pst, placebo_rej_dyadic=float(np.mean(plc[:, 0] < 0.05)),
                placebo_rej_strat=float(np.mean(plc[:, 1] < 0.05)))


def decompose(i, j, d, zz):
    """Node effects (centred), edge residuals and distances of one session's pair z values."""
    ok = np.isfinite(zz); i, j, d, zz = i[ok], j[ok], d[ok], zz[ok]
    nodes = np.unique(np.r_[i, j]); pos = {v: k for k, v in enumerate(nodes)}
    pi, pj = np.vectorize(pos.get)(i), np.vectorize(pos.get)(j)
    cls, ci_ = np.unique(d, return_inverse=True)
    X = np.zeros((len(zz), len(cls) + len(nodes)))
    X[np.arange(len(zz)), ci_] = 1
    X[np.arange(len(zz)), len(cls) + pi] += 1; X[np.arange(len(zz)), len(cls) + pj] += 1
    beta = np.linalg.lstsq(X, zz, rcond=None)[0]
    a = beta[len(cls):]; a = a - a.mean()
    e = zz - X @ beta
    key = pd.MultiIndex.from_arrays([np.minimum(i, j), np.maximum(i, j)])
    return pd.Series(a, index=nodes), pd.Series(e, index=key), pd.Series(d, index=key)


def persistence(sessions, min_sessions=6):
    """Persistence of node and edge terms of one participant-array.

    sessions: list of dicts with session_id ('<pid>_day_<d>'), i, j (electrode identifiers), d (mm), z (Fisher z).
    """
    sess = sorted({s["session_id"] for s in sessions}, key=lambda s: int(s.split("_")[2]))
    if len(sess) < min_sessions:
        return None
    dec = {s["session_id"]: decompose(s["i"], s["j"], s["d"], s["z"]) for s in sessions}
    h1, h2 = sess[: len(sess) // 2], sess[len(sess) // 2:]
    na = pd.concat([dec[s][0] for s in h1], axis=1).mean(1); nb = pd.concat([dec[s][0] for s in h2], axis=1).mean(1)
    ea = pd.concat([dec[s][1] for s in h1], axis=1).mean(1); eb = pd.concat([dec[s][1] for s in h2], axis=1).mean(1)
    dd = pd.concat([dec[s][2] for s in sess], axis=1).mean(1)
    jn = na.index.intersection(nb.index); je = ea.index.intersection(eb.index)
    row = dict(n_sessions=len(sess), rho_node=stats.spearmanr(na[jn], nb[jn]).correlation)
    for lab, mk in [("0.4mm", np.isclose(dd[je], 0.4, atol=0.002)), ("far", dd[je].values >= 2.4)]:
        jj = je[mk]
        row[f"rho_edge_{lab}"] = stats.spearmanr(ea[jj], eb[jj]).correlation
        row[f"cov_edge_{lab}"] = float(np.cov(ea[jj], eb[jj])[0, 1])
        row[f"sd_edge_{lab}"] = float(np.sqrt(np.var(ea[jj]) * np.var(eb[jj])) ** 0.5)
    return row
