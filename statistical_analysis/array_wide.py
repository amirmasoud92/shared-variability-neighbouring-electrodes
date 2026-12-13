"""Local excess without the array-wide component, on interior electrodes, and array characteristics.

Per array (active electrodes and distance classes as modeling.subspaces; full-model residuals R):
  ex_noCM      local excess after subtracting, in every trial, the mean residual over the array's electrodes;
  ex_noPC1/3   after removing the 1 or 3 leading principal components of the standardised residuals (estimated on the
               training folds, removed from the test fold); pc<k>_share: out-of-fold share of standardised variance;
  ex_interior  local excess of electrodes off the outermost rows and columns (>= 5 near and far pairs);
  prof_<v>_<k> mean correlation in distance class k for v in V1, noCM, noPC1.
Participant estimate: median over sessions of the session mean over arrays, bootstrap SE (statistical_analysis.bootstrap),
  random-effects estimate over participants (statistical_analysis.meta_analysis).
Array characteristics (per participant and array): sessions, median electrode count and local excess, median
  percentage of synchronous-event bins, median noise SD and impedance of the nearest yield record within 7 days, and
  the median fraction of electrodes with a spike tail (feature_extraction.spike_tail).
"""
import numpy as np
import pandas as pd

from feature_extraction.residuals import corr_mat, crossfit_residuals
from modeling.pair_model import CLASSES, dist_classes
from modeling.subspaces import MIN_ELECTRODES, MIN_PAIRS
from statistical_analysis.bootstrap import N_SESSION_BOOT, participant_estimates
from statistical_analysis.meta_analysis import random_effects

COLUMNS = ["ex_V1", "ex_noCM", "ex_noPC1", "ex_noPC3", "ex_interior", "pc1_share"]


def remove_pcs(R, folds, k):
    out = np.empty_like(R); share = []
    for te in folds:
        tr = np.setdiff1d(np.arange(len(R)), te)
        mu, sd = R[tr].mean(0), R[tr].std(0); sd[sd == 0] = 1
        Ztr = (R[tr] - mu) / sd; Zte = (R[te] - mu) / sd
        ev, V = np.linalg.eigh(Ztr.T @ Ztr / len(tr)); V = V[:, ::-1][:, :k]; ev = ev[::-1]
        out[te] = Zte - (Zte @ V) @ V.T
        share.append(ev[:k].sum() / ev.sum())
    return out, float(np.mean(share))


def interior_mask(xy):
    gx, gy = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
    return (gx > gx.min()) & (gx < gx.max()) & (gy > gy.min()) & (gy < gy.max())


def array_row(Xall, xyfull, Z1, folds):
    """Array-wide controls of one array (Xall: trial SBP of all electrodes; xyfull: their grid positions)."""
    act = np.flatnonzero(Xall.std(0) > 1e-9)
    Xa = Xall[:, act]; p = Xa.shape[1]; xy = xyfull[act]
    if p < MIN_ELECTRODES:
        return None
    R = crossfit_residuals(Xa, Z1, folds)
    iu, dd, cls = dist_classes(xy)
    near = cls == 0; farm = cls == len(CLASSES)
    if near.sum() < MIN_PAIRS or farm.sum() < MIN_PAIRS:
        return None
    inter = interior_mask(xyfull)[act]; both = inter[iu[0]] & inter[iu[1]]
    Rcm = R - R.mean(1, keepdims=True)
    R1, s1 = remove_pcs(R, folds, 1); R3, s3 = remove_pcs(R, folds, 3)
    row = dict(n_el=p, n_interior=int(inter.sum()), n_near_int=int((near & both).sum()),
               n_far_int=int((farm & both).sum()), pc1_share=s1, pc3_share=s3)
    for lab, M in [("V1", R), ("noCM", Rcm), ("noPC1", R1), ("noPC3", R3)]:
        cv = corr_mat(M)[iu]
        row[f"ex_{lab}"] = cv[near].mean() - cv[farm].mean()
        if lab != "noPC3":
            for k in range(len(CLASSES) + 1):
                m = cls == k
                row[f"prof_{lab}_{k}"] = cv[m].mean() if m.any() else np.nan
        if lab == "V1":
            row["ex_interior"] = ((cv[near & both].mean() - cv[farm & both].mean())
                                  if (near & both).sum() >= MIN_PAIRS and (farm & both).sum() >= MIN_PAIRS else np.nan)
    return row


def participant_table(D, rng, cols=COLUMNS, n_boot=N_SESSION_BOOT):
    """Participant medians and bootstrap SEs of each column (resamples drawn column by column, participant by
    participant)."""
    E = {}
    for c in cols:
        est = participant_estimates(D.groupby(["participant_id", "session_id"])[c].mean(), rng, n_boot, with_mean=False)
        for p, r in est.iterrows():
            E.setdefault(p, {})[c] = r.med; E[p][c + "_se"] = r.se_med; E[p]["n"] = r.n
    return pd.DataFrame(E).T


def pooled(E, cols=COLUMNS[:5]):
    out = {}
    for c in cols:
        out[c] = random_effects(E[c].astype(float).values, E[c + "_se"].astype(float).values)
    return out


def array_characteristics(S, sync, A, Yd, max_gap_days=7):
    """Characteristics of each participant-array.

    S: per-array local-excess rows (participant_id, session_id, array, day, n_el, ex_V1); sync: rows of
    statistical_analysis.synchronous_events.sync_events with participant_id; A: array-session spike-tail predictors
    (feature_extraction.spike_tail.array_predictors); Yd: electrode yield records (participant_id, post_implant_day,
    array, noise_sd_uV, impedance).
    """
    Ya = Yd.groupby(["participant_id", "array", "post_implant_day"]).agg(noise=("noise_sd_uV", "median"),
                                                                       imp=("impedance", "median")).reset_index()
    Ya = Ya.rename(columns={"post_implant_day": "yday"}).sort_values("yday")
    hs = S[["participant_id", "session_id", "array", "day"]].drop_duplicates().sort_values("day")
    hs = hs.merge(A[["session_id", "participant_id", "array", "frac_ti1", "lr45"]],
                  on=["session_id", "participant_id", "array"], how="left")
    hs = pd.merge_asof(hs, Ya, left_on="day", right_on="yday", by=["participant_id", "array"], direction="nearest")
    hs.loc[(hs.day - hs.yday).abs() > max_gap_days, ["noise", "imp"]] = np.nan
    rows = []
    for (p, a), g in S.groupby(["participant_id", "array"]):
        h = hs[(hs.participant_id == p) & (hs.array == a)]
        sy = sync[(sync.participant_id == p) & (sync.array == a)]
        rows.append(dict(participant=p, array=a, sessions=g.session_id.nunique(), n_el=int(g.n_el.median()),
                         ex_V1=g.ex_V1.median(), sync_bins_pct=100 * sy.frac_bins.median() if len(sy) else np.nan,
                         sync_sessions=len(sy), noise_uV=h.noise.median(), imp_kOhm=h.imp.median(),
                         frac_tail=h.frac_ti1.median()))
    return pd.DataFrame(rows)
