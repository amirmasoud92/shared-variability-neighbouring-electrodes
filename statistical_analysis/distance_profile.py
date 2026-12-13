"""Residual pair correlations as a function of inter-electrode distance.

Pair matrices (per session, feature in {sbp, tx_4_5} and residual version in {V0, V1, V2}): Pearson correlation of
  the residual trial features of electrodes that vary in every version (SD > 1e-9); within each array and, for
  two-array sessions, between the arrays (cross block). Keys: '<feat>|<array>|<ver>', '<feat>|x|<ver>',
  '<feat>|<array>|keep', '<array>|id', '<array>|xy'.
Distance profile (per array): mean correlation of pairs at each exact distance (0.4, 0.566, 0.8, 0.894, 1.131 mm;
  tolerance 0.002 mm), of within-array pairs >= 2.4 mm ('far') and of the cross block ('cross').
Local excess: r(0.4 mm) - r(far). Session value = mean over arrays; participant value = median over sessions;
  summary across participants: statistical_analysis.meta_analysis.t_summary.
"""
import numpy as np

from feature_extraction.residuals import corr_mat, residual_versions
from preprocessing.braingate_sessions import array_electrode_ids, array_feature, array_xy, window_average

EXACT = [0.4, 0.566, 0.8, 0.894, 1.131]
FEATS = ["sbp", "tx_4_5"]
VERS = ["V0", "V1", "V2"]
PITCH_MM = 0.4


def residual_pair_matrices(S, cov, feature_fn=array_feature, feats=FEATS):
    """Pair matrices of one session (S from preprocessing.braingate_sessions.load_session with status 'ok').
    feature_fn: array_feature, or feature_extraction.residuals.harmonic_array_feature for the added-harmonic test."""
    arrays = S["arrays"]
    X = {}
    for a in arrays:
        for f in feats:
            W_ = window_average(feature_fn(S, a, f), S["window"])
            X[(a, f)] = dict(raw=W_, **residual_versions(W_, S, cov))
    pairs = dict(arrays=np.array(arrays))
    for f in feats:
        for a in arrays:
            m = np.all([X[(a, f)][v].std(0) > 1e-9 for v in VERS], 0)
            pairs[f"{f}|{a}|keep"] = m
            for v in VERS:
                pairs[f"{f}|{a}|{v}"] = corr_mat(X[(a, f)][v][:, m]).astype(np.float32)
        if len(arrays) == 2:
            A, B = arrays; mA, mB = pairs[f"{f}|{A}|keep"], pairs[f"{f}|{B}|keep"]
            for v in VERS:
                pairs[f"{f}|x|{v}"] = corr_mat(X[(A, f)][v][:, mA], X[(B, f)][v][:, mB]).astype(np.float32)
    for a in arrays:
        pairs[f"{a}|id"] = array_electrode_ids(S, a)
        pairs[f"{a}|xy"] = array_xy(S, a)
    return pairs, X


def grid_pairs(xy):
    """Upper-triangle pairs and distances (mm, 3 decimals) of grid positions xy."""
    iu = np.triu_indices(len(xy), 1)
    return iu, np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1) * PITCH_MM, 3)


def profile_rows(z, session_id, feats=FEATS, vers=VERS, with_pairs=("sbp", "V1")):
    """Distance-profile rows of one session's pair matrices z (dict or npz); also the Fisher-z pair lists of the
    feature/version in with_pairs (for the adjacency and persistence analyses)."""
    pid = session_id.split("_")[0]
    arrays = [str(a) for a in z["arrays"]]
    keys = set(z.files) if hasattr(z, "files") else set(z)
    prof, pairz = [], []
    for feat in feats:
        for ver in vers:
            cross = float(np.nanmean(z[f"{feat}|x|{ver}"])) if f"{feat}|x|{ver}" in keys else np.nan
            for a in arrays:
                keep = z[f"{feat}|{a}|keep"]; xy = z[f"{a}|xy"][keep]; ids = z[f"{a}|id"][keep]
                iu, d = grid_pairs(xy)
                C = z[f"{feat}|{a}|{ver}"][iu]
                row = dict(session_id=session_id, participant_id=pid, array=a, feature=feat, version=ver,
                           far=float(np.nanmean(C[d >= 2.4])), cross=cross)
                for dd in EXACT:
                    mk = np.isclose(d, dd, atol=0.002)
                    row[f"r{dd}"] = float(np.nanmean(C[mk])) if mk.any() else np.nan
                prof.append(row)
                if (feat, ver) == tuple(with_pairs):
                    pairz.append(dict(session_id=session_id, participant_id=pid, array=a, i=ids[iu[0]], j=ids[iu[1]],
                                      d=d, z=np.arctanh(np.clip(C, -0.999, 0.999))))
    return prof, pairz


def session_values(P, feature, version):
    """Session values (mean over arrays) of the profile table P for one feature and residual version."""
    s = P[(P.feature == feature) & (P.version == version)]
    return s.groupby(["participant_id", "session_id"]).mean(numeric_only=True)


def local_excess(P, feature="sbp", version="V1", dist=0.4):
    """Participant medians of the session excess r(dist) - r(far)."""
    sv = session_values(P, feature, version)
    return (sv[f"r{dist}"] - sv.far).groupby("participant_id").median()


def excess_over_cross(P, feature, version, dist=0.4):
    """Participant medians of r(dist) - cross and of far - cross (two-array sessions)."""
    q = session_values(P, feature, version).dropna(subset=["cross"])
    return ((q[f"r{dist}"] - q.cross).groupby("participant_id").median(),
            (q.far - q.cross).groupby("participant_id").median())


def retained_fraction(P, feature="sbp"):
    """Participant ratio of the full-model to the cosine-model 0.4-mm excess."""
    return (local_excess(P, feature, "V1") / local_excess(P, feature, "V0")).round(4)


# ---------------------------------------------------------------- synchronous-event exclusion (cosine model)

EXACT_SYNC = [0.4, 0.566, 0.8, 0.894, 1.131, 1.2, 1.265, 1.442, 1.6]


def sync_profile_rows(z, session_id, feats=("sbp", "tx_4_5", "tx_3"), versions=("C", "Cs")):
    """Mean correlation at exact distances and for far pairs (dist = 99) of the all-bin (C) and synchronous-bin-
    excluded (Cs) pair matrices of statistical_analysis.synchronous_events.sync_pair_matrices, with the cross-array mean."""
    pid = session_id.split("_")[0]
    arrays = [str(a) for a in z["arrays"]]
    keys = set(z.files) if hasattr(z, "files") else set(z)
    rows = []
    for feat in feats:
        cross = {v: float(np.nanmean(z[f"{feat}|x|{v}"])) for v in versions if f"{feat}|x|{v}" in keys}
        for a in arrays:
            keep = z[f"{feat}|{a}|keep"]; xy = z[f"{a}|xy"][keep]
            iu, d = grid_pairs(xy)
            for nm in versions:
                v = z[f"{feat}|{a}|{nm}"][iu]
                for dd in EXACT_SYNC:
                    mk = np.isclose(d, dd, atol=0.002)
                    if mk.any():
                        rows.append(dict(session_id=session_id, participant_id=pid, feature=feat, array=a, version=nm,
                                         dist=dd, mean=float(np.nanmean(v[mk])), n=int(mk.sum()),
                                         cross=cross.get(nm, np.nan)))
                far = d >= 2.4
                rows.append(dict(session_id=session_id, participant_id=pid, feature=feat, array=a, version=nm, dist=99.0,
                                 mean=float(np.nanmean(v[far])), n=int(far.sum()), cross=cross.get(nm, np.nan)))
    return rows


def sync_profile_summary(P, feature, version, dist):
    """Participant medians of the raw correlation at dist (99 = far), of its excess over the cross-array mean, and
    of the cross-array mean."""
    s = P[(P.feature == feature) & (P.version == version)]
    sm = s.groupby(["participant_id", "session_id", "dist"]).agg(mean=("mean", "mean"), cross=("cross", "first")).reset_index()
    sm["excess"] = sm["mean"] - sm["cross"]
    q = sm[sm.dist == dist]
    xc = (sm.dropna(subset=["cross"]).groupby(["participant_id", "session_id"]).cross.first()
          .groupby("participant_id").median())
    return (q.groupby("participant_id")["mean"].median(),
            q.dropna(subset=["cross"]).groupby("participant_id")["excess"].median(), xc)
