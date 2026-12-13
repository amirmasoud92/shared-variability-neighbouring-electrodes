"""Simulation of instantaneous linear mixing and its removal by ZCA whitening.

Segment: 120 s from 60 s after the recording start, spiking band of the unreferenced signal (filter started 1 s
  earlier), good channels (feature_extraction.spiking_features.good_channels).
Conditions:
  real     the segment as recorded;
  shifted  every channel circularly shifted by its own random offset (10 s to segment length - 10 s), which removes
           genuine inter-channel structure;
  mixed    shifted, then y <- y (I + s A), s = 1 (empirical) and 2, with A_ab the spike-triggered amplitude on channel b
           at the trigger sample of channel a's events relative to a's own trough (statistical_analysis.source_tests; negative
           or missing values set to 0).
Per condition: local excess (0.4 mm - >= 2.4 mm) of the common-average power and -4.5 SD counts and of their
  ZCA-whitened counterparts (feature_extraction.spiking_features.segment_features); three shift draws.
Summary: per feature type, the whitened / common-average share of the excess (real and mixed), the mean over draws
  of the shifted excess (expected near 0), and whether the empirical mixing created an excess to remove (mixed s = 1
  common-average power excess exceeds the shifted one by more than 0.01).
"""
import numpy as np
import pandas as pd
from scipy.signal import sosfilt

from feature_extraction.spiking_features import feature_correlation, good_channels, segment_features, spiking_band_sos

SEG0, SEGLEN = 60, 120
N_DRAWS = 3
SCALES = (1, 2)
FEATURES = ["ms", "tx45", "ms_w", "tx45_w"]
PAIRS = [("power", "ms", "ms_w"), ("count45", "tx45", "tx45_w")]


def near_far(F, near, far, iu):
    v = feature_correlation(F)[iu]
    return float(v[near].mean() - v[far].mean())


def mixing_matrix(P, ng):
    """A (channels x channels) from the pair table P (i, j, a_ab, a_ba) of statistical_analysis.source_tests.pair_statistics."""
    A = np.zeros((ng, ng))
    ab = np.nan_to_num(P.a_ab.values); ba = np.nan_to_num(P.a_ba.values)
    A[P.i.values, P.j.values] = np.maximum(ab, 0); A[P.j.values, P.i.values] = np.maximum(ba, 0)
    return A


def load_segment(X, conv, fs, g, seg0=SEG0, seglen=SEGLEN):
    """Spiking band of the good channels g over the segment (samples x channels, float32)."""
    BIN = int(round(fs * 0.01)); sos = spiking_band_sos(fs)
    s0 = int(fs * seg0); n = int(fs * seglen) // BIN * BIN; pre = int(fs)
    return sosfilt(sos, np.asarray(X[s0 - pre:s0 + n][:, g], np.float32) * conv, axis=0)[pre:].astype(np.float32)


def simulate(Y, A, xy, fs, rng, n_draws=N_DRAWS, scales=SCALES):
    """Local excess of each condition and feature."""
    BIN = int(round(fs * 0.01)); n, ng = Y.shape
    iu = np.triu_indices(ng, 1)
    dist = np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1), 3)
    near = np.isclose(dist, 0.4, atol=0.01); far = dist >= 2.4
    rows = []

    def record(cond, draw, scale, F):
        for k in FEATURES:
            rows.append(dict(condition=cond, draw=draw, scale=scale, feature=k, near_minus_far=near_far(F[k], near, far, iu)))

    record("real", -1, 0, segment_features(Y, fs, BIN))
    for dr in range(n_draws):
        off = rng.integers(int(fs * 10), n - int(fs * 10), ng)
        Ys = np.empty_like(Y)
        for j in range(ng):
            Ys[:, j] = np.roll(Y[:, j], off[j])
        record("shifted", dr, 0, segment_features(Ys, fs, BIN))
        for sc in scales:
            M = (np.eye(ng) + sc * A).astype(np.float32)
            record("mixed", dr, sc, segment_features(Ys @ M, fs, BIN))
    return pd.DataFrame(rows)


def session_simulation(X, conv, fs, xy_all, P, rng):
    """Whole procedure for one recording: good channels, mixing matrix from the pair table P, segment, simulation."""
    good, _, _ = good_channels(X, conv, fs, spiking_band_sos(fs))
    g = np.flatnonzero(good)
    A = mixing_matrix(P, len(g))
    return simulate(load_segment(X, conv, fs, g), A, xy_all[g], fs, rng)


def mixing_summary(d):
    """Per feature type: real, shifted and mixed excess (common average and whitened) and whitened shares."""
    def val(cond, feat, scale=None):
        q = d[(d.condition == cond) & (d.feature == feat)]
        if scale is not None:
            q = q[q.scale == scale]
        return float(q.near_minus_far.mean())

    rows = []
    for name, car, wh in PAIRS:
        r = {"feature": name}
        r["real_car"], r["real_white"] = val("real", car), val("real", wh)
        r["real_share"] = r["real_white"] / r["real_car"]
        r["shift_car"], r["shift_white"] = val("shifted", car), val("shifted", wh)
        qs = d[(d.condition == "shifted") & d.feature.isin([car, wh])]
        r["shift_maxabs"] = float(qs.near_minus_far.abs().max())
        for sc in SCALES:
            r[f"mix{sc}_car"], r[f"mix{sc}_white"] = val("mixed", car, sc), val("mixed", wh, sc)
            r[f"mix{sc}_share"] = r[f"mix{sc}_white"] / r[f"mix{sc}_car"]
        r["shifted_null"] = abs(r["shift_car"]) < 0.01 and abs(r["shift_white"]) < 0.01
        if name == "power":
            r["mixing_creates_excess"] = r["mix1_car"] - r["shift_car"] > 0.01
        rows.append(r)
    return pd.DataFrame(rows)
