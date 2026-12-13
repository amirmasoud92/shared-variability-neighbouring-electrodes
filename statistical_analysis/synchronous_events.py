"""Synchronous threshold-crossing events and their exclusion.

Per array, a 10-ms bin is a synchronous event if the number of channels with a released -4.5 sigma crossing reaches
K*, the smallest K whose probability under independent channels (Poisson-binomial tail, each channel's session rate)
is below 1/T (T = number of bins). Excluded bins are the union over arrays.
Exclusion: window means of the trial features over the non-excluded bins of each trial's 300-ms window.
Pair matrices (cosine-model residuals, in-sample, on [1, label, log d]), per feature (sbp, tx_4_5, tx_3) and array:
  C all bins; Cs synchronous bins excluded; and the cross-array blocks. Electrodes kept if the residuals of all bins,
  of odd bins, of even bins and of the non-excluded bins vary (SD > 1e-9).
"""
import numpy as np

from feature_extraction.residuals import corr_mat
from preprocessing.braingate_sessions import array_electrode_ids, array_feature, array_xy
from utils.release_utils import array_channel_indices

FEATS = ["sbp", "tx_4_5", "tx_3"]


def poibin_tail(p):
    """P(K >= k) for k = 0..len(p) under independent Bernoulli(p_i)."""
    pmf = np.zeros(len(p) + 1); pmf[0] = 1.0
    for q in p:
        pmf[1:] = pmf[1:] * (1 - q) + pmf[:-1] * q; pmf[0] *= (1 - q)
    return pmf[::-1].cumsum()[::-1]


def k_star(r):
    """K* and the tail probabilities of a bins x channels boolean crossing matrix r."""
    T = r.shape[0]
    tail = poibin_tail(r.mean(0))
    Kst = int(np.argmax(tail < 1.0 / T)) if (tail < 1.0 / T).any() else r.shape[1] + 1
    return Kst, tail


def sync_events(S):
    """Synchronous-bin mask (union over arrays) and one row per array: K*, observed and expected numbers of events,
    mean rate, fraction of bins, cumulative fraction of window bins excluded."""
    d, T, w1 = S["data"], S["T"], S["window"]
    syncmask = np.zeros(T, bool); rows = []
    for a in S["arrays"]:
        ch = array_channel_indices(S["electrodes"], a)
        r = np.nan_to_num(np.asarray(d["neural"]["tx_4_5"], float)[:, ch]) > 0
        k_t = r.sum(1)
        Kst, tail = k_star(r)
        obs = int((k_t >= Kst).sum()); syncmask |= k_t >= Kst
        rows.append(dict(array=a, T=T, K_star=Kst, n_obs=obs, n_exp=float(tail[Kst] * T) if Kst <= r.shape[1] else 0.0,
                         mean_rate_hz=float(r.mean() * 100), frac_bins=obs / T, frac_window_bins=float(syncmask[w1].mean())))
    return syncmask, rows


def window_means(F, w1, wm=None):
    """Trial means of F over the window: all bins (mean, then non-finite to 0) or, with wm (trials x window bins,
    True = kept), over the kept bins (non-finite to 0 first)."""
    if wm is None:
        return np.nan_to_num(F[w1].astype(float).mean(1))
    Ws = np.where(wm[:, :, None], np.nan_to_num(F[w1].astype(float)), np.nan)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(np.nanmean(Ws, 1))


def sync_pair_matrices(S, syncmask, feats=FEATS):
    """C / Cs pair matrices of one session and the trial SBP with all bins and with synchronous bins excluded."""
    n, w1, arrays = S["n_trials"], S["window"], S["arrays"]
    wm = ~syncmask[w1]
    Z = np.column_stack([np.ones(n), S["label"], S["log_distance"]])

    def res_(Xw):
        Xw = np.nan_to_num(Xw)
        return Xw - Z @ np.linalg.lstsq(Z, Xw, rcond=None)[0]

    F = {(a, f): array_feature(S, a, f) for a in arrays for f in feats}
    X, Xo, Xe, Xs = {}, {}, {}, {}
    for k, v in F.items():
        W_ = np.nan_to_num(v[w1].astype(float))
        X[k] = res_(W_.mean(1)); Xo[k] = res_(W_[:, 1::2].mean(1)); Xe[k] = res_(W_[:, 0::2].mean(1))
        Ws = np.where(wm[:, :, None], W_, np.nan)
        with np.errstate(invalid="ignore"):
            Xs[k] = res_(np.nanmean(Ws, 1))
    pairs = dict(arrays=np.array(arrays))
    for f in feats:
        for a in arrays:
            k = (a, f)
            m = (X[k].std(0) > 1e-9) & (Xo[k].std(0) > 1e-9) & (Xe[k].std(0) > 1e-9) & (Xs[k].std(0) > 1e-9)
            pairs[f"{f}|{a}|keep"] = m
            pairs[f"{f}|{a}|C"] = corr_mat(X[k][:, m]).astype(np.float32)
            pairs[f"{f}|{a}|Cs"] = corr_mat(Xs[k][:, m]).astype(np.float32)
        if len(arrays) == 2:
            A, B = arrays; mA, mB = pairs[f"{f}|{A}|keep"], pairs[f"{f}|{B}|keep"]
            pairs[f"{f}|x|C"] = corr_mat(X[(A, f)][:, mA], X[(B, f)][:, mB]).astype(np.float32)
            pairs[f"{f}|x|Cs"] = corr_mat(Xs[(A, f)][:, mA], Xs[(B, f)][:, mB]).astype(np.float32)
    for a in arrays:
        pairs[f"{a}|id"] = array_electrode_ids(S, a); pairs[f"{a}|xy"] = array_xy(S, a)
    sbp = {a: window_means(F[(a, "sbp")], w1) for a in arrays}
    sbp_sync = {a: window_means(F[(a, "sbp")], w1, wm) for a in arrays}
    return pairs, sbp, sbp_sync


def sync_table(Sy):
    """Participant medians over array-sessions of K*, fraction of bins, fraction of window bins and event count."""
    return Sy.groupby("participant_id").agg(K=("K_star", "median"), frac=("frac_bins", "median"),
                                            win=("frac_window_bins", "median"), nobs=("n_obs", "median"))


def decoder_excess(Dd, control, measure="corr"):
    """Participant medians of the session within - cross difference and of the cross-array value of the shared error
    (within = mean over both arrays; session value = mean over draws)."""
    Dd = Dd.copy()
    Dd["kind"] = np.where(Dd.pair_type.str.startswith("within"), "within",
                          np.where(Dd.pair_type == "cross", "cross", Dd.pair_type))
    s = Dd[(Dd.control == control) & Dd.kind.isin(["within", "cross"])]
    sv = s.groupby(["participant_id", "session_id", "kind"])[measure].mean().unstack()
    sv["excess"] = sv["within"] - sv["cross"]
    return sv.excess.groupby("participant_id").median(), sv.cross.groupby("participant_id").median()
