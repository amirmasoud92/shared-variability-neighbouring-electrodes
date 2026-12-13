"""10-ms features of raw broadband recordings: power, threshold counts, referencing and ZCA whitening.

Spiking band: causal fourth-order Butterworth band-pass, 250-5000 Hz (500-7500 Hz for one whitening setting).
Good channels: robust SD (1.4826 x median absolute value) of the spiking band over the first 60 s within 0.2-5 times
  the median over channels, and fewer than 0.1% saturated samples (|raw| >= 32760).
Power: mean square of the spiking band in 10-ms bins. Counts: downward crossings of -3 or -4.5 robust SD (SD from the
  first 60 s) per 10-ms bin.
References: none; common average (mean of the good channels subtracted); regression referencing (each channel minus
  its least-squares prediction from the other good channels, ridge 1e-6 x trace / channels, weights from every third
  sample of the first 60 s).
ZCA whitening: W = V diag(1 / sqrt(max(ev, 1e-6 max ev))) V^T from the covariance (every third sample) of the first
  60 s (first 30 s of a segment in the mixing simulation) (Kessy et al. 2018).
Feature correlation: each 10-ms feature minus its centred 1-s moving average (100 bins), Pearson correlation over
  the whole recording.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfilt_zi

BAND = (250, 5000)
CAL_S = 60
SATURATION = 32760


def spiking_band_sos(fs, band=BAND):
    return butter(4, list(band), "bandpass", fs=fs, output="sos")


def robust_sd(y):
    return 1.4826 * np.median(np.abs(y), 0)


def good_channels(X, conv, fs, sos, cal_s=CAL_S):
    """Good-channel mask, the filtered first cal_s seconds (all channels) and their robust SD."""
    CAL = int(fs * cal_s)
    y0 = sosfilt(sos, np.asarray(X[:CAL], np.float32) * conv, axis=0)
    sd_none = robust_sd(y0); sat = (np.abs(np.asarray(X[:CAL])) >= SATURATION).mean(0)
    med = np.median(sd_none)
    good = (sd_none > 0.2 * med) & (sd_none < 5 * med) & (sat < 0.001)
    return good, y0, sd_none


def zca_matrix(Y, floor=1e-6):
    C = np.cov(Y.astype(np.float64).T); ev, V = np.linalg.eigh(C)
    return V @ np.diag(1 / np.sqrt(np.maximum(ev, floor * ev.max()))) @ V.T


def regression_reference_weights(yg, ridge=1e-6):
    """Column i: least-squares weights predicting channel i from the other channels (every third sample)."""
    G = yg[::3].T @ yg[::3]; ng = G.shape[0]
    W = np.zeros((ng, ng))
    for i in range(ng):
        o = np.r_[0:i, i + 1:ng]
        W[o, i] = np.linalg.solve(G[np.ix_(o, o)] + ridge * np.trace(G) / ng * np.eye(ng - 1), G[o, i])
    return W


def downward_crossings(prev, y, sd, k):
    """Downward crossings of -k sd between consecutive samples; prev is the last sample of the previous chunk."""
    yy = np.vstack([prev, y])
    return (yy[1:] < -k * sd) & (yy[:-1] >= -k * sd)


def detrend_1s(F, width=100):
    A = F.astype(np.float64)
    return A - uniform_filter1d(A, width, axis=0, mode="nearest")


def feature_correlation(F):
    """Correlation matrix of detrended 10-ms features (constant channels give zero correlations)."""
    A = detrend_1s(F); sdv = A.std(0); sdv[sdv == 0] = np.nan
    Az = np.nan_to_num((A - A.mean(0)) / sdv)
    return Az.T @ Az / len(Az)


def reference_pass(X, conv, fs, bin_=300, chunk_s=10, cal_s=CAL_S):
    """Power and -3 / -4.5 SD counts per 10-ms bin under no reference, common average and regression referencing,
    and the sums for zero-lag voltage correlations (every third sample). Used for the Brochier recordings."""
    K, nch = X.shape
    CAL, CHUNK = fs * cal_s, fs * chunk_s
    sos = spiking_band_sos(fs)
    y0 = sosfilt(sos, X[:CAL].astype(np.float32) * conv, axis=0)
    sd0 = robust_sd(y0); sat = (np.abs(X[:CAL]) >= SATURATION).mean(0)
    med = np.median(sd0)
    good = (sd0 > 0.2 * med) & (sd0 < 5 * med) & (sat < 0.001)
    g = np.flatnonzero(good); ng = len(g)
    yg = y0[:, g].astype(np.float64)
    W = regression_reference_weights(yg)

    def refs(y):
        return {"none": y, "car": y - y.mean(1, keepdims=True), "lrr": y - y @ W}

    sd = {k: robust_sd(v) for k, v in refs(yg[::3]).items()}
    del y0, yg
    nb = K // bin_
    feats = {(r, f): np.zeros((nb, ng), np.float32) for r in sd for f in ["ms", "tx3", "tx45"]}
    vs = {r: (np.zeros((ng, ng)), np.zeros(ng), 0) for r in sd}
    zi = sosfilt_zi(sos)[:, :, None] * np.zeros((1, 1, nch)); prev = {}
    for s0 in range(0, nb * bin_, CHUNK):
        s1 = min(nb * bin_, s0 + CHUNK)
        y, zi = sosfilt(sos, X[s0:s1].astype(np.float32) * conv, axis=0, zi=zi)
        R = refs(y[:, g].astype(np.float64))
        b0 = s0 // bin_; nbc = (s1 - s0) // bin_
        for r, v in R.items():
            S, m, c = vs[r]; vv = v[::3]
            vs[r] = (S + vv.T @ vv, m + vv.sum(0), c + len(vv))
            feats[(r, "ms")][b0:b0 + nbc] = (v ** 2).reshape(nbc, bin_, ng).mean(1)
            p = prev.get(r, v[:1]); prev[r] = v[-1:]
            for f, k in [("tx3", 3.0), ("tx45", 4.5)]:
                feats[(r, f)][b0:b0 + nbc] = downward_crossings(p, v, sd[r], k).reshape(nbc, bin_, ng).sum(1)
    return dict(good=good, sd0=sd0, features=feats, voltage_sums=vs)


def voltage_correlation(sums):
    S, m, c = sums
    Cv = S / c - np.outer(m / c, m / c); dv = np.sqrt(np.diag(Cv))
    return Cv / np.outer(dv, dv)


def raw_session_pass(X, conv, fs, n, n_sta=1000, pairs=True):
    """One causal pass over a raw recording (good channels only).

    Returns 10-ms features of the common-average-referenced band (power 'ms') and of the ZCA-whitened unreferenced
    band ('ms_w', 'tx3_w', 'tx45_w'); event times of -3 and -4.5 SD crossings of the common-average-referenced band
    ('events_car'); and, if pairs, event times of -4.5 SD crossings of the unreferenced band ('events') and the
    sums of the unreferenced band over +-1 ms around the first n_sta events of each channel ('sta', 'n_sta').
    """
    nch = X.shape[1]; HW = int(round(fs * 0.001)); BIN = int(round(fs * 0.01)); CHUNK = BIN * 1000
    sos = spiking_band_sos(fs)
    good, y0, sd_none = good_channels(X, conv, fs, sos)
    g = np.flatnonzero(good); ng = len(g)
    yc0 = y0[:, g] - y0[:, g].mean(1, keepdims=True); sd_car = robust_sd(yc0)
    sdn = sd_none[g]
    Wh = zca_matrix(y0[::3][:, g])
    sd_w = robust_sd(y0[::2][:, g].astype(np.float64) @ Wh)
    del y0, yc0
    ev_none = [[] for _ in range(ng)]; ev_car = {k: [[] for _ in range(ng)] for k in (3.0, 4.5)}
    sta = np.zeros((ng, 2 * HW + 1, ng)); nsta = np.zeros(ng, int)
    nb = n // BIN
    feat = {k: np.zeros((nb, ng), np.float32) for k in ["ms", "ms_w", "tx3_w", "tx45_w"]}
    zi = sosfilt_zi(sos)[:, :, None] * np.zeros((1, 1, nch)); prev_n = prev_c = prev_w = None
    for s0 in range(0, nb * BIN, CHUNK):
        s1 = min(nb * BIN, s0 + CHUNK)
        xr = np.asarray(X[s0:s1], np.float32) * conv
        y, zi = sosfilt(sos, xr, axis=0, zi=zi)
        yn = y[:, g]; yc = yn - yn.mean(1, keepdims=True)
        b0 = s0 // BIN; nbc = (s1 - s0) // BIN
        feat["ms"][b0:b0 + nbc] = (yc.astype(np.float64) ** 2).reshape(nbc, BIN, ng).mean(1)
        yw = yn.astype(np.float64) @ Wh
        feat["ms_w"][b0:b0 + nbc] = (yw ** 2).reshape(nbc, BIN, ng).mean(1)
        pw = yw[:1] if s0 == 0 else prev_w; prev_w = yw[-1:]
        for k_, nm_ in ((3.0, "tx3_w"), (4.5, "tx45_w")):
            feat[nm_][b0:b0 + nbc] = downward_crossings(pw, yw, sd_w, k_).reshape(nbc, BIN, ng).sum(1)
        pc = yc[:1] if prev_c is None else prev_c
        if pairs:
            pn = yn[:1] if prev_n is None else prev_n
            r, c = np.nonzero(downward_crossings(pn, yn, sdn, 4.5))
            for j in range(ng):
                t = r[c == j]
                ev_none[j].append(t + s0)
                if nsta[j] < n_sta:
                    t = t[(t >= HW) & (t < len(yn) - HW)][:n_sta - nsta[j]]
                    if len(t):
                        sta[j] += yn[t[:, None] + np.arange(-HW, HW + 1)[None]].sum(0); nsta[j] += len(t)
        prev_n, prev_c = yn[-1:], yc[-1:]
        for k in (3.0, 4.5):
            r, c = np.nonzero(downward_crossings(pc, yc, sd_car, k))
            for j in range(ng):
                ev_car[k][j].append(r[c == j] + s0)
    out = dict(good=good, channels=g, bin=BIN, half_width=HW, n_bins=nb, features=feat,
               events_car={k: [np.concatenate(e) for e in v] for k, v in ev_car.items()})
    if pairs:
        out.update(events=[np.concatenate(e) for e in ev_none], sta=sta / np.maximum(nsta, 1)[:, None, None], n_sta=nsta)
    return out


def whitening_variants_pass(X, conv, fs, n, bands=None):
    """10-ms power and counts after ZCA whitening in two bands (250-5000 and 500-7500 Hz) and two channel sets
    (good channels; all channels, read at the good channels), the common-average power and the common-average
    -3 / -4.5 SD event times. Also returns, per variant, the largest absolute off-diagonal correlation of the
    whitened first 60 s (a check that whitening decorrelates)."""
    bands = bands or {"b250": (250, 5000), "b500": (500, 7500)}
    nch = X.shape[1]; CAL = int(fs * CAL_S); BIN = int(round(fs * 0.01)); CHUNK = BIN * 1000
    sos = {b: spiking_band_sos(fs, f) for b, f in bands.items()}
    x0 = np.asarray(X[:CAL], np.float32) * conv
    y0 = {b: sosfilt(s, x0, axis=0) for b, s in sos.items()}
    sd_none = robust_sd(y0["b250"]); sat = (np.abs(np.asarray(X[:CAL])) >= SATURATION).mean(0)
    med = np.median(sd_none); good = (sd_none > 0.2 * med) & (sd_none < 5 * med) & (sat < 0.001)
    g = np.flatnonzero(good); ng = len(g)
    yc0 = y0["b250"][:, g] - y0["b250"][:, g].mean(1, keepdims=True); sd_car = robust_sd(yc0)
    del yc0, x0
    WV = {}
    for b in bands:
        WV[(b, "good")] = (zca_matrix(y0[b][::3][:, g]), g, np.arange(ng))
        WV[(b, "all")] = (zca_matrix(y0[b][::3]), np.arange(nch), g)
    sd_w, offd = {}, {}
    for key, (W, cin, cout) in WV.items():
        yw = (y0[key[0]][::2][:, cin].astype(np.float64) @ W)[:, cout]
        sd_w[key] = robust_sd(yw)
        R = np.corrcoef(yw.T); offd[key] = float(np.abs(R[~np.eye(ng, dtype=bool)]).max())
    del y0
    nb = n // BIN
    feat = {(key, m): np.zeros((nb, ng), np.float32) for key in WV for m in ("ms", "tx3", "tx45")}
    feat["ms_car"] = np.zeros((nb, ng), np.float32)
    ev_car = {k: [[] for _ in range(ng)] for k in (3.0, 4.5)}
    zi = {b: sosfilt_zi(s)[:, :, None] * np.zeros((1, 1, nch)) for b, s in sos.items()}
    prev_w = {}; prev_c = None
    for s0 in range(0, nb * BIN, CHUNK):
        s1 = min(nb * BIN, s0 + CHUNK)
        xr = np.asarray(X[s0:s1], np.float32) * conv
        y = {}
        for b in bands:
            y[b], zi[b] = sosfilt(sos[b], xr, axis=0, zi=zi[b])
        b0 = s0 // BIN; nbc = (s1 - s0) // BIN
        yn = y["b250"][:, g]; yc = yn - yn.mean(1, keepdims=True)
        feat["ms_car"][b0:b0 + nbc] = (yc.astype(np.float64) ** 2).reshape(nbc, BIN, ng).mean(1)
        for key, (W, cin, cout) in WV.items():
            yw = (y[key[0]][:, cin].astype(np.float64) @ W)[:, cout]
            feat[(key, "ms")][b0:b0 + nbc] = (yw ** 2).reshape(nbc, BIN, ng).mean(1)
            pw = yw[:1] if s0 == 0 else prev_w[key]; prev_w[key] = yw[-1:]
            for k_, nm_ in ((3.0, "tx3"), (4.5, "tx45")):
                feat[(key, nm_)][b0:b0 + nbc] = downward_crossings(pw, yw, sd_w[key], k_).reshape(nbc, BIN, ng).sum(1)
        pc = yc[:1] if prev_c is None else prev_c; prev_c = yc[-1:]
        for k in (3.0, 4.5):
            r, c = np.nonzero(downward_crossings(pc, yc, sd_car, k))
            for j in range(ng):
                ev_car[k][j].append(r[c == j] + s0)
    return dict(good=good, channels=g, bin=BIN, n_bins=nb, features=feat, max_offdiag_r=offd,
                events_car={k: [np.concatenate(e) for e in v] for k, v in ev_car.items()})


def segment_features(Y, fs, BIN, cal_s=30):
    """10-ms features of a spiking-band segment Y (samples x channels, unreferenced): common-average power and
    -4.5 SD counts ('ms', 'tx45') and the same after ZCA whitening ('ms_w', 'tx45_w'); robust SD and whitening
    covariance from the first cal_s seconds of the segment."""
    T, ng = Y.shape; nb = T // BIN; CAL = int(fs * cal_s)
    Yc = Y - Y.mean(1, keepdims=True)
    sd_c = robust_sd(Yc[:CAL:2])
    Wh = zca_matrix(Y[:CAL:3]).astype(np.float32)
    F = {k: np.zeros((nb, ng), np.float32) for k in ["ms", "tx45", "ms_w", "tx45_w"]}
    sd_w = None; chunk = BIN * 500
    prev_c = prev_w = None
    for s0 in range(0, nb * BIN, chunk):
        s1 = min(nb * BIN, s0 + chunk); b0 = s0 // BIN; nbc = (s1 - s0) // BIN
        yc = Yc[s0:s1]; yw = Y[s0:s1] @ Wh
        if sd_w is None:
            sd_w = robust_sd(Y[:CAL:2] @ Wh)
        F["ms"][b0:b0 + nbc] = (yc.astype(np.float64) ** 2).reshape(nbc, BIN, ng).mean(1)
        F["ms_w"][b0:b0 + nbc] = (yw.astype(np.float64) ** 2).reshape(nbc, BIN, ng).mean(1)
        for nm, yy_, sd_, prev in [("tx45", yc, sd_c, prev_c), ("tx45_w", yw, sd_w, prev_w)]:
            p = yy_[:1] if prev is None else prev
            F[nm][b0:b0 + nbc] = downward_crossings(p, yy_, sd_, 4.5).reshape(nbc, BIN, ng).sum(1)
        prev_c, prev_w = yc[-1:], yw[-1:]
    return F
