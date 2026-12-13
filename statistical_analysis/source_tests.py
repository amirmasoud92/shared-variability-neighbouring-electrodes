"""Tests of the sources of shared variability in the macaque raw data.

Pairs of good channels; distance on the 0.4-mm grid; near = 0.4 mm, far = >= 2.4 mm.
Zero-lag coincidences: events (-4.5 robust SD downward crossings of the unreferenced spiking band) of channel b
  within |lag| <= 1 sample of events of channel a, against the count expected from the 1-5 ms flanks (per-sample
  rate); coincidence index log10((observed + 0.5) / (expected + 0.5)). Pairs need >= 50 events on each channel.
Spike-triggered neighbour amplitude a_ab: the unreferenced spiking band of channel b averaged over +-1 ms around the
  first 1000 events of channel a, at the trigger sample, divided by the trough of channel a's own average (defined
  only for a negative trough); waveform correlation: correlation of the two averages.
Coincidence index regression: index on distance-class dummies plus the adjacent-pin indicator, with 500
  permutations of the indicator within distance classes.
Coincidence removal: deletion of every common-average-referenced event that has an event on any other good channel
  within +-1 sample; compared with matched random deletion (same number per channel, 10 repeats) and with
  time-shifted surrogates (each channel's events circularly shifted by an independent uniform integer shift in
  [-30, +30] ms, then the same removal; 10 repeats).
Connector banks and interior electrodes: near - far for pairs on the same bank, on different banks, and for pairs of
  interior electrodes (off the outermost rows and columns); pair correlations regressed on exact-distance classes
  plus same-bank and adjacent-pin indicators (adjusted 0.4 mm - far contrast and the two coefficients).
Referencing: mean correlation at exact distances and of far pairs for the zero-lag voltage and the 10-ms features
  under no reference, common average and regression referencing.
Block bootstraps (statistical_analysis.bootstrap): 90% intervals of near - far for the referencing features and for the
  source-test features, and of the share of the -4.5 SD count excess that survives coincidence removal.
Grasp trials: late-window (300-800 ms after switch release) trial means minus trial-type means; near - far
  correlation over trials with a 90% trial-bootstrap interval.
"""
import numpy as np
import pandas as pd

from feature_extraction.spiking_features import detrend_1s, feature_correlation, voltage_correlation
from preprocessing.macaque_recordings import PITCH_MM, adjacent_pins
from statistical_analysis.bootstrap import (BLOCK_BINS, N_BLOCK_BOOT, N_TRIAL_BOOT, block_correlation, block_draws,
                                  block_near_far, block_sums, percentile_interval)

NEAR_ATOL = 0.01


def macaque_pairs(xy):
    """Upper-triangle pair indices, distances (mm, 3 decimals) and near / far masks of positions xy (mm)."""
    iu = np.triu_indices(len(xy), 1)
    dist = np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1), 3)
    return iu, dist, np.isclose(dist, 0.4, atol=NEAR_ATOL), dist >= 2.4


def near_minus_far(F, iu, near, far):
    """Local excess of detrended 10-ms features F (bins x channels)."""
    v = feature_correlation(F)[iu]
    return float(v[near].mean() - v[far].mean())


def _lag_count(ea, eb, lo, hi):
    """Events of b within [lo, hi] samples (absolute lag) of events of a."""
    return int((np.searchsorted(eb, ea + hi, "right") - np.searchsorted(eb, ea + lo, "left")).sum()
               + (np.searchsorted(eb, ea - lo, "right") - np.searchsorted(eb, ea - hi, "left")).sum()
               - (np.searchsorted(eb, ea, "right") - np.searchsorted(eb, ea, "left")).sum() * (lo == 0))


def pair_statistics(events, sta, hw, xy, bank=None, pin=None, min_events=50):
    """Coincidence index and spike-triggered amplitudes for every pair of channels.

    events: sorted event samples per channel; sta: spike-triggered averages (trigger channel x lag x channel);
    hw: samples in 1 ms. Returns one row per pair (i < j) with ci0, a_ab, a_ba, r_ab, r_ba and dist (and adjacency
    and same-bank indicators when bank and pin are given).
    """
    ng = len(events); iu = np.triu_indices(ng, 1)
    dist = np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1), 3)
    lo1, hi5 = hw, 5 * hw
    rows = []
    for a, b in zip(*iu):
        ea, eb = events[a], events[b]
        if len(ea) < min_events or len(eb) < min_events:
            rows.append(dict(i=a, j=b)); continue
        c0 = _lag_count(ea, eb, 0, 1); cfl = _lag_count(ea, eb, lo1 + 1, hi5)
        e0 = cfl / (2 * (hi5 - lo1)) * 3
        tr_a = sta[a, hw, a]; tr_b = sta[b, hw, b]
        rows.append(dict(i=a, j=b, n_a=len(ea), n_b=len(eb), c0=c0, e0=e0, ci0=np.log10((c0 + 0.5) / (e0 + 0.5)),
                         a_ab=sta[a, hw, b] / tr_a if tr_a < 0 else np.nan, a_ba=sta[b, hw, a] / tr_b if tr_b < 0 else np.nan,
                         r_ab=np.corrcoef(sta[a, :, a], sta[a, :, b])[0, 1], r_ba=np.corrcoef(sta[b, :, b], sta[b, :, a])[0, 1]))
    P = pd.DataFrame(rows)
    P["dist"] = dist
    if bank is not None:
        P["adj"] = adjacent_pins(bank, pin, iu).astype(int)
        P["same_bank"] = (bank[iu[0]] == bank[iu[1]]).astype(int)
    return P


def distance_class(d):
    return pd.cut(d, [0, 0.45, 0.6, 1.21, 2.39, 99], labels=["0.4", "0.57", "0.8-1.2", "1.2-2.4", ">=2.4"])


def class_medians(P, by_adjacency=False):
    """Median coincidence index, spike-triggered amplitude (mean of both directions) and waveform correlation."""
    P = P.dropna(subset=["ci0"]).copy()
    P["dc"] = distance_class(P.dist); P["a"] = P[["a_ab", "a_ba"]].mean(1); P["r"] = P[["r_ab", "r_ba"]].mean(1)
    keys = ["dc", "adj"] if by_adjacency else "dc"
    return P.groupby(keys, observed=True).agg(n=("ci0", "size"), ci0=("ci0", "median"), sta_amp=("a", "median"),
                                              sta_r=("r", "median"))


def adjacency_coincidence_test(P, rng=None, n_perm=500):
    """Coefficient of the adjacent-pin indicator on the coincidence index given distance class, permutation p."""
    rng = np.random.default_rng(3) if rng is None else rng
    P = P.dropna(subset=["ci0"]).copy()
    P["dc"] = distance_class(P.dist)
    Z = pd.get_dummies(P.dc).astype(float).values
    b = np.linalg.lstsq(np.column_stack([Z, P.adj.values]), P.ci0.values, rcond=None)[0]
    perm = []
    for _ in range(n_perm):
        pa = P.adj.values.copy()
        for c in P.dc.unique():
            m = (P.dc == c).values; pa[m] = rng.permutation(pa[m])
        perm.append(np.linalg.lstsq(np.column_stack([Z, pa]), P.ci0.values, rcond=None)[0][-1])
    return b[-1], (np.sum(np.abs(perm) >= abs(b[-1])) + 1) / (n_perm + 1)


def sorted_events(events_k):
    """All events of all channels, sorted by time: (times, channels)."""
    allt = np.concatenate(events_k); allc = np.concatenate([np.full(len(e), j) for j, e in enumerate(events_k)])
    o = np.argsort(allt, kind="stable")
    return allt[o], allc[o]


def coincident(allt, allc):
    """Events with an event on another channel within +-1 sample (neighbours up to 3 positions apart)."""
    coinc = np.zeros(len(allt), bool)
    for sh in (1, 2, 3):
        dt = allt[sh:] - allt[:-sh]; dc = allc[sh:] != allc[:-sh]; m = (dt <= 1) & dc
        coinc[sh:] |= m; coinc[:-sh] |= m
    return coinc


def event_counts(t, c, nb, ng, bin_):
    Fm = np.zeros((nb, ng), np.float32); bi = t // bin_; ok = bi < nb
    np.add.at(Fm, (bi[ok], c[ok]), 1)
    return Fm


def car_count_features(events_car, nb, bin_):
    """10-ms -3 and -4.5 SD counts of the common-average band, all events and coincidence-cleaned, and the
    fraction of events removed."""
    feat, frac = {}, {}
    for k in (3.0, 4.5):
        tag = "3" if k == 3.0 else "45"
        allt, allc = sorted_events(events_car[k]); coinc = coincident(allt, allc); ng = len(events_car[k])
        feat[f"tx{tag}"] = event_counts(allt, allc, nb, ng, bin_)
        feat[f"tx{tag}_clean"] = event_counts(allt[~coinc], allc[~coinc], nb, ng, bin_)
        frac[f"tx{tag}_clean"] = float(coinc.mean())
    return feat, frac


def coincidence_removal_controls(events_car, nb, bin_, fs, iu, near, far, rng, n_rep=10, shift_ms=30.0):
    """Near - far of common-average counts before and after coincidence removal, under matched random deletion and
    in time-shifted surrogates (means over repeats). rng: the published values used np.random.default_rng(23)."""
    T = nb * bin_; smax = int(round(shift_ms * fs / 1000)); ng = len(events_car[4.5])
    NF = lambda F: near_minus_far(F, iu, near, far)  # noqa: E731
    rows, removal = [], {}
    for k in (3.0, 4.5):
        tag = "3" if k == 3.0 else "45"
        allt, allc = sorted_events(events_car[k])
        coinc = coincident(allt, allc)
        F_all = event_counts(allt, allc, nb, ng, bin_); F_cl = event_counts(allt[~coinc], allc[~coinc], nb, ng, bin_)
        rows.append(dict(measure=f"tx{tag}", near_minus_far=NF(F_all), frac_removed=0.0))
        rows.append(dict(measure=f"tx{tag}_clean", near_minus_far=NF(F_cl), frac_removed=float(coinc.mean())))
        nrm = np.bincount(allc[coinc], minlength=ng)
        vr = []
        for _ in range(n_rep):
            keep = np.ones(len(allt), bool)
            for j in range(ng):
                if nrm[j]:
                    idx = np.flatnonzero(allc == j); keep[rng.choice(idx, nrm[j], replace=False)] = False
            vr.append(NF(event_counts(allt[keep], allc[keep], nb, ng, bin_)))
        rows.append(dict(measure=f"tx{tag}_random_deletion", near_minus_far=float(np.mean(vr)),
                         frac_removed=float(coinc.mean()), sd_over_repeats=float(np.std(vr))))
        vs_all, vs_cl, fs_ = [], [], []
        for _ in range(n_rep):
            sh = rng.integers(-smax, smax + 1, ng)
            ts = (allt + sh[allc]) % T; o2 = np.argsort(ts, kind="stable"); ts, cs = ts[o2], allc[o2]
            cz = coincident(ts, cs); fs_.append(cz.mean())
            vs_all.append(NF(event_counts(ts, cs, nb, ng, bin_)))
            vs_cl.append(NF(event_counts(ts[~cz], cs[~cz], nb, ng, bin_)))
        rows.append(dict(measure=f"tx{tag}_surrogate", near_minus_far=float(np.mean(vs_all)), frac_removed=0.0,
                         sd_over_repeats=float(np.std(vs_all))))
        rows.append(dict(measure=f"tx{tag}_surrogate_clean", near_minus_far=float(np.mean(vs_cl)),
                         frac_removed=float(np.mean(fs_)), sd_over_repeats=float(np.std(vs_cl))))
        removal[k] = (float(coinc.mean()), float(np.mean(fs_)))
    return rows, removal


def bank_design(xy, bank, pin):
    """Pair masks and regression design for the connector-bank and interior-electrode contrasts."""
    ng = len(xy); iu = np.triu_indices(ng, 1)
    dist = np.round(np.linalg.norm(xy[iu[0]] - xy[iu[1]], axis=1), 3)
    near = np.isclose(dist, 0.4, atol=NEAR_ATOL); far = dist >= 2.4
    same = bank[iu[0]] == bank[iu[1]]; adj = same & (np.abs(pin[iu[0]] - pin[iu[1]]) == 1)
    gx, gy = np.round(xy[:, 0] / PITCH_MM).astype(int), np.round(xy[:, 1] / PITCH_MM).astype(int)
    inter = (gx > gx.min()) & (gx < gx.max()) & (gy > gy.min()) & (gy < gy.max())
    both_in = inter[iu[0]] & inter[iu[1]]
    ucls = np.unique(dist[dist < 2.4]); cls = np.full(len(dist), -1)
    for k, v in enumerate(ucls):
        cls[np.isclose(dist, v, atol=0.004)] = k
    cls[far] = len(ucls)
    Z = np.column_stack([(cls == k).astype(float) for k in range(len(ucls) + 1)] + [same.astype(float), adj.astype(float)])
    sel = {"nf_all": (near, far), "nf_samebank": (near & same, far & same), "nf_diffbank": (near & ~same, far & ~same),
           "nf_interior": (near & both_in, far & both_in)}
    return dict(iu=iu, dist=dist, near=near, far=far, same=same, adj=adj, interior=inter, sel=sel, Z=Z,
                k_near=int(np.flatnonzero(np.isclose(ucls, 0.4, atol=0.01))[0]), k_far=len(ucls))


def bank_statistics(v, design):
    """Near - far contrasts by pair set (>= 5 pairs each) and the bank / adjacent-pin regression of pair values v."""
    out = {k: (v[a].mean() - v[b].mean()) if a.sum() >= 5 and b.sum() >= 5 else np.nan
           for k, (a, b) in design["sel"].items()}
    beta = np.linalg.lstsq(design["Z"], v, rcond=None)[0]
    out["bank_effect"] = beta[-2]; out["adj_effect"] = beta[-1]
    out["nf_adjusted"] = beta[design["k_near"]] - beta[design["k_far"]]
    return out


def bank_interior_bootstrap(F, design, n_boot=2000, block=BLOCK_BINS, seed=31):
    """Full-session bank and interior statistics of one 10-ms feature and their 90% block-bootstrap intervals.
    A new generator (seed) is created for each feature."""
    iu = design["iu"]
    A = detrend_1s(F)
    sdv = A.std(0); sdv[sdv == 0] = np.nan
    Az = np.nan_to_num((A - A.mean(0)) / sdv)
    full = bank_statistics((Az.T @ Az / len(Az))[iu], design)
    S1, S2, nblk = block_sums(A, block)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        b = rng.integers(0, nblk, nblk)
        C, _ = block_correlation(S1, S2, b, block)
        bs.append(bank_statistics(C[iu], design))
    B = pd.DataFrame(bs)
    out = {}
    for k, val in full.items():
        lo, hi = np.nanpercentile(B[k], [5, 95]) if B[k].notna().any() else (np.nan, np.nan)
        out[k] = (val, lo, hi)
    return out, nblk


# ---------------------------------------------------------------- referencing and block bootstraps

EXACT = [0.4, 0.566, 0.8, 0.894, 1.131, 1.2, 1.265, 1.442, 1.6]


def grid_distances(grid, iu):
    """Pair distances (mm, 3 decimals) from grid column and row."""
    return np.round(np.linalg.norm(grid[iu[0]] - grid[iu[1]], axis=1) * PITCH_MM, 3)


def reference_summary(ref_pass, grid):
    """Mean correlation at exact distances (tolerance 0.002 mm) and of far pairs (>= 2.4 mm) for the zero-lag voltage
    and the detrended 10-ms features under each reference (ref_pass: feature_extraction.spiking_features.reference_pass;
    grid: column and row of the good channels)."""
    feats, vs = ref_pass["features"], ref_pass["voltage_sums"]
    ng = grid.shape[0]; iu = np.triu_indices(ng, 1); dist = grid_distances(grid, iu)
    rows = []
    for r in vs:
        mats = {"volt": voltage_correlation(vs[r])}
        for f in ["ms", "tx3", "tx45"]:
            mats[f"{f}_10"] = feature_correlation(feats[(r, f)])
        for meas, C in mats.items():
            v = C[iu]
            row = dict(reference=r, measure=meas, n_channels=ng)
            for dd in EXACT:
                row[f"d{dd}"] = float(v[np.isclose(dist, dd, atol=0.002)].mean())
            row["far"] = float(v[dist >= 2.4].mean())
            rows.append(row)
    return rows


def reference_block_bootstrap(features, grid, rng, n_boot=N_BLOCK_BOOT, block=BLOCK_BINS):
    """Near - far of each detrended 10-ms feature ({(reference, feature): bins x channels}) from all whole blocks and
    its 90% block-bootstrap interval; draws are made feature by feature from one generator (the published values used
    np.random.default_rng(5))."""
    ng = grid.shape[0]; iu = np.triu_indices(ng, 1); dist = grid_distances(grid, iu)
    near = np.isclose(dist, 0.4, atol=0.002); far = dist >= 2.4
    rows = []
    for (r, f), F in features.items():
        S1, S2, nblk = block_sums(detrend_1s(F), block)
        full = block_near_far(S1, S2, np.arange(nblk), iu, near, far, block, drop_constant=False)
        bs = np.array([block_near_far(S1, S2, rng.integers(0, nblk, nblk), iu, near, far, block, drop_constant=False)
                       for _ in range(n_boot)])
        lo, hi = percentile_interval(bs)
        rows.append(dict(reference=r, measure=f + "_10", n_blocks=nblk, near_minus_far=full, nf_lo90=lo, nf_hi90=hi))
    return rows


def origin_block_bootstrap(features, xy, rng, n_boot=N_BLOCK_BOOT, block=BLOCK_BINS):
    """Near - far of each 10-ms feature ({name: bins x channels}, must include 'ms', 'tx45', 'tx45_clean') with 90%
    block-bootstrap intervals (one set of block draws shared by all features; pairs with a constant channel in the
    resample are dropped), and the share tx45_clean / tx45. The published values used np.random.default_rng(11)."""
    iu, dist, near, far = macaque_pairs(xy)
    blocks, full = {}, {}
    for nm, F in features.items():
        full[nm] = near_minus_far(F, iu, near, far)
        blocks[nm] = block_sums(detrend_1s(F), block)
    nblk = blocks["ms"][2]
    B = block_draws(nblk, rng, n_boot)

    def nf(nm, sel):
        S1, S2, _ = blocks[nm]
        return block_near_far(S1, S2, sel, iu, near, far, block, drop_constant=True)

    rows = []
    for nm in features:
        bs = np.array([nf(nm, b) for b in B])
        rows.append(dict(measure=nm, n_blocks=nblk, near_minus_far=full[nm], blocks_value=nf(nm, np.arange(nblk)),
                         lo90=np.percentile(bs, 5), hi90=np.percentile(bs, 95)))
    sh = np.array([nf("tx45_clean", b) / nf("tx45", b) for b in B])
    rows.append(dict(measure="share_tx45_surviving_cleaning", n_blocks=nblk, near_minus_far=full["tx45_clean"] / full["tx45"],
                     blocks_value=nf("tx45_clean", np.arange(nblk)) / nf("tx45", np.arange(nblk)),
                     lo90=np.percentile(sh, 5), hi90=np.percentile(sh, 95)))
    return rows


# ---------------------------------------------------------------- grasp trials

LATE = np.arange(30, 80)   # 300-800 ms after switch release, 10-ms bins


def grasp_trial_table(trials, ts0, bin_, n_bins):
    """Switch-release bin of each correct trial (preprocessing.macaque_recordings.grasp_trials), trials whose
    800-ms post-release window lies in the recording, and the trial type (grip x force, 4 types)."""
    T = trials.copy()
    T["b_sr"] = (T.t_sr - ts0) // bin_
    T = T[(T.b_sr >= 0) & (T.b_sr + 80 < n_bins)].reset_index(drop=True)
    T["type"] = (T.grip == "PG").astype(int).values * 2 + (T.force == "HF").astype(int).values
    return T


def grasp_zscored(features):
    """Session z-scores of 10-ms common-average features: log power (floor at the 0.1th percentile of positive
    values) and the -3 / -4.5 SD counts."""
    z = {}
    v = np.log(np.maximum(features["ms"].astype(float), np.percentile(features["ms"][features["ms"] > 0], 0.1)))
    z["ms"] = (v - v.mean(0)) / v.std(0)
    for k in ["tx3", "tx45"]:
        v = features[k].astype(float); s = v.std(0); s[s == 0] = 1; z[k] = (v - v.mean(0)) / s
    return z


def trial_residuals(z, T, window=LATE):
    """Late-window trial means of each electrode minus the mean of its trial type."""
    R = z[T.b_sr.values[:, None] + window[None]].mean(1)
    ty = T["type"].values
    for t in np.unique(ty):
        R[ty == t] -= R[ty == t].mean(0)
    return R


def trial_residual_excess(R, xy, rng, n_boot=N_TRIAL_BOOT):
    """Near - far correlation of trial residuals R with a 90% trial-bootstrap interval. rng is shared with the other
    analyses of the session (the published values used one np.random.default_rng(12) for both sessions, drawn after
    the session's grasp-decoding resamples)."""
    iu, dist, near, far = macaque_pairs(xy)

    def nf(Rm):
        sd = Rm.std(0); okc = sd > 0
        C = np.corrcoef(Rm[:, okc].T); full = np.full((len(sd), len(sd)), np.nan); full[np.ix_(okc, okc)] = C
        v = full[iu]
        return np.nanmean(v[near]) - np.nanmean(v[far]), np.nanmean(v[near]), np.nanmean(v[far])

    e, mn, mf = nf(R)
    bs = [nf(R[rng.integers(0, len(R), len(R))])[0] for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [5, 95])
    return dict(near=mn, far=mf, near_minus_far=e, lo90=lo, hi90=hi)


def whitening_variant_rows(wv_pass, xy):
    """Near - far of each whitening variant (feature_extraction.spiking_features.whitening_variants_pass) and of the
    common-average power; measure names '<m>_w_<band>_<set>'."""
    iu, dist, near, far = macaque_pairs(xy)
    feat, offd = wv_pass["features"], wv_pass["max_offdiag_r"]
    rows = [dict(measure=f"{m}_w_{key[0]}_{key[1]}", near_minus_far=near_minus_far(feat[(key, m)], iu, near, far),
                 max_offdiag_r=offd[key]) for key in offd for m in ("ms", "tx3", "tx45")]
    rows.append(dict(measure="ms", near_minus_far=near_minus_far(feat["ms_car"], iu, near, far)))
    return rows


def controls_block_bootstrap(features, xy, rng, n_boot=N_BLOCK_BOOT, block=BLOCK_BINS):
    """90% block-bootstrap intervals of near - far for the common-average -4.5 SD count ('tx45') and the whitened
    variants ({name: features}), and of each whitened -4.5 SD variant's share of the tx45 excess (one set of draws;
    constant-channel pairs dropped). The published values used np.random.default_rng(11)."""
    iu, dist, near, far = macaque_pairs(xy)
    bks = {nm: block_sums(detrend_1s(F), block) for nm, F in features.items()}
    nblk = bks["tx45"][2]
    B = block_draws(nblk, rng, n_boot)

    def nfb(nm, sel):
        S1, S2, _ = bks[nm]
        return block_near_far(S1, S2, sel, iu, near, far, block, drop_constant=True)

    ci = {nm: np.percentile([nfb(nm, b) for b in B], [5, 95]) for nm in bks}
    for nm in [k for k in bks if k.startswith("tx45_w_")]:
        ci["share_" + nm] = np.percentile([nfb(nm, b) / nfb("tx45", b) for b in B], [5, 95])
    return ci, nblk
