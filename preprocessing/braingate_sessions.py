"""BrainGate decoding sessions: session sets, trials, labels, trial covariates and folds.

Session sets (data_dir is the release folder that contains decoding/<participant>/<participant>_day_<d>_*.mat)
  development_sessions : up to n_per = 20 sessions per participant (T5-T11), evenly spaced over the session list.
                         In T5, T7, T8 and T9 the list holds only sessions in which both arrays reached an SBP dSNR of
                         at least 1.0 in the release's decoding summary (decoding_summary.csv), and no T5 session
                         within 30 days of post-implant day 2107 (change of task coordinates).
  heldout_sessions     : every other decoding session of T5-T11.
  t2t3_sessions        : every decoding session of T2 and T3.
Trials (load_session): the release's movement-attempt periods. A trial is kept if the cursor-to-target distance 40 ms
  after onset exceeds the release's far distance and the 300-ms window (30 bins of 10 ms) starting at the
  participant's median reaction time fits in the session. Label: unit vector from cursor to target 40 ms after
  onset; d: that distance. Sessions with fewer than 150 trials are not analysed.
Trial feature: mean of the block-normalised feature over the 300-ms window.
Trial covariates: peak cursor speed in the window, a reaction-time proxy (first bin of the trial's first 1.5 s at
  which cursor speed reaches 25% of its peak) and the parallel and perpendicular components of the previous target
  direction; each standardised over trials.
Folds: up to ten folds of whole task blocks when a session has at least four blocks, else ten contiguous folds.
"""
import glob
import os

import numpy as np
import pandas as pd
import scipy.io as sio

from utils.release_utils import (FAR_DISTANCE_REFERENCE_TIME, blockwise_normalize_features, duration_to_samples,
                                 far_distance_epoch_mask, resolve_decoding_far_distance)

BIN_S = 0.01
WIN = 30                      # 300-ms window, 10-ms bins
MIN_TRIALS = 150
DSNR_MIN = 1.0
T5_TASK_CHANGE_DAY, T5_EXCLUDED_DAYS = 2107, 30
DUAL_ARRAY = ["T5", "T7", "T8", "T9", "T11"]
MAIN_COHORT = ["T5", "T6", "T7", "T8", "T9", "T10", "T11"]


def session_day(path):
    return int(os.path.basename(path).split("_")[2])


def session_name(path):
    return "_".join(os.path.basename(path).split("_")[:3]).replace(".mat", "")


def session_files(data_dir, participant):
    """Decoding files of one participant, ordered by post-implant day."""
    return sorted(glob.glob(os.path.join(data_dir, "decoding", participant, "*.mat")), key=session_day)


def reaction_time_steps(decoding_summary):
    """Participant median reaction time (10-ms steps) from the release's decoding summary (SBP rows); the value of
    the combined-array rows is used where it exists."""
    s = decoding_summary[decoding_summary.feature_name == "sbp"]
    rt_all = s.groupby("participant_id").selected_reaction_time_steps_median.median().round().astype(int).to_dict()
    rt_comb = (s[s.array_name == "combined"].groupby("participant_id")
               .selected_reaction_time_steps_median.median().round().astype(int).to_dict())
    return {**rt_all, **rt_comb}


def dual_array_eligible(data_dir, decoding_summary, dsnr_min=DSNR_MIN):
    """Two-array sessions in which both arrays reached the SBP dSNR criterion (T5 task-change window excluded).
    Returned in sorted path order, which is the order the development draw is spaced over."""
    s = decoding_summary[(decoding_summary.feature_name == "sbp") & (decoding_summary.array_name != "combined")]
    piv = s.pivot_table(index="session_id", columns="array_name", values="dsnr")
    ok = {sid for sid, r in piv.iterrows() if r.notna().sum() == 2 and (r.dropna() >= dsnr_min).all()}
    sel = []
    for pid in DUAL_ARRAY:
        for f in session_files(data_dir, pid):
            if pid == "T5" and abs(session_day(f) - T5_TASK_CHANGE_DAY) <= T5_EXCLUDED_DAYS:
                continue
            if session_name(f) in ok:
                sel.append(f)
    return sorted(set(sel))


def _interleave(files):
    byp = {}
    for f in files:
        byp.setdefault(os.path.basename(f).split("_")[0], []).append(f)
    return [v[k] for k in range(max(map(len, byp.values()))) for v in byp.values() if k < len(v)]


def _evenly_spaced(files, n_per):
    idx = np.unique(np.linspace(0, len(files) - 1, min(n_per, len(files))).round().astype(int))
    return [files[i] for i in idx]


def development_sessions(data_dir, decoding_summary, n_per=20):
    sel = []
    dual = dual_array_eligible(data_dir, decoding_summary)
    for pid in ["T5", "T7", "T8", "T9"]:
        sel += _evenly_spaced([f for f in dual if os.path.basename(f).startswith(pid + "_")], n_per)
    for pid in ["T6", "T10", "T11"]:
        sel += _evenly_spaced(session_files(data_dir, pid), n_per)
    return _interleave(sel)


def heldout_sessions(data_dir, decoding_summary, n_per=20):
    dev = {os.path.basename(f) for f in development_sessions(data_dir, decoding_summary, n_per)}
    fs = [f for p in MAIN_COHORT for f in session_files(data_dir, p) if os.path.basename(f) not in dev]
    return _interleave(fs)


def t2t3_sessions(data_dir):
    return [f for p in ["T2", "T3"] for f in session_files(data_dir, p)]


def fold_indices(block_id, n):
    """Cross-fitting folds: <= 10 groups of consecutive whole blocks if >= 4 blocks, else 10 contiguous chunks."""
    ub = pd.unique(block_id)
    if len(ub) >= 4:
        groups = np.array_split(ub, min(10, len(ub)))
        return [np.flatnonzero(np.isin(block_id, g)) for g in groups]
    return np.array_split(np.arange(n), 10)


def load_session(path, rt_steps, covariate_window=True):
    """Trials, labels, onset distance, folds and window indices of one session.

    covariate_window: also require the trial's first 1.5 s (used by the trial covariates) to lie inside the session
    and re-apply the 150-trial rule after removing non-finite labels (residual-model analyses). The
    synchronous-event analysis used covariate_window=False.
    Returns a dict; 'status' is 'ok' or 'fewer than 150 trials'.
    """
    d = sio.loadmat(path, simplify_cells=True)
    pid = str(d["participant_id"]); day = int(d["post_implant_day"]); sid = f"{pid}_day_{day}"
    cur = np.asarray(d["cursor_position"], float)[:, :2]; tgt = np.asarray(d["target_position"], float)[:, :2]
    err = tgt - cur
    ep_all = np.column_stack([d["trials"]["trial_start_index"], d["trials"]["trial_end_index"]]).astype(int)
    blk_all = np.asarray(d["trials"]["block_id"])
    far = resolve_decoding_far_distance(pid, session_id=sid)
    keep = far_distance_epoch_mask(err, ep_all, bin_size=BIN_S, far_distance=far)
    ref = max(1, duration_to_samples(FAR_DISTANCE_REFERENCE_TIME, BIN_S))
    rt = rt_steps[pid]
    el = d["electrodes"]; earr = np.asarray(el["array"]).astype(str); arrays = sorted(set(earr))
    T = cur.shape[0]
    tidx = np.arange(len(ep_all))
    ok = keep & (ep_all[:, 0] + rt + WIN + 100 < T) & (ep_all[:, 0] + ref < T)
    if covariate_window:
        ok = ok & (ep_all[:, 0] + 150 < T)
    S = dict(data=d, participant_id=pid, day=day, session_id=sid, cursor=cur, target=tgt, epochs_all=ep_all,
             blocks_all=blk_all, electrodes=el, electrode_array=earr, arrays=arrays, T=T, rt=rt, ref=ref)
    ep, blk, tid = ep_all[ok], blk_all[ok], tidx[ok]
    if len(ep) < MIN_TRIALS:
        return dict(S, status="fewer than 150 trials", n_trials=len(ep))
    e0 = err[ep[:, 0] + ref]; dist0 = np.linalg.norm(e0, axis=1); Lo = e0 / dist0[:, None]
    good = np.all(np.isfinite(Lo), 1)
    ep, blk, tid, Lo, dist0 = ep[good], blk[good], tid[good], Lo[good], dist0[good]
    n = len(ep); folds = fold_indices(blk, n)
    if covariate_window and n < MIN_TRIALS:
        return dict(S, status="fewer than 150 trials", n_trials=n)
    w1 = ep[:, 0:1] + rt + np.arange(WIN)[None]
    return dict(S, status="ok", n_trials=n, epochs=ep, blocks=blk, trial_index=tid, label=Lo, onset_distance=dist0,
                angle=np.arctan2(Lo[:, 1], Lo[:, 0]), log_distance=np.log(dist0), folds=folds, window=w1)


def trial_covariates(S):
    """Peak speed in the window, reaction-time proxy, previous-target direction (parallel, perpendicular); z-scored."""
    cur, tgt, T = S["cursor"], S["target"], S["T"]
    ep, ep_all, tid, Lo, w1 = S["epochs"], S["epochs_all"], S["trial_index"], S["label"], S["window"]
    n = len(ep)
    perp = np.column_stack([-Lo[:, 1], Lo[:, 0]])
    V = np.vstack([np.diff(cur, axis=0), np.zeros((1, 2))]); sp = np.linalg.norm(V, axis=1)
    peak_win = sp[w1].max(1)
    first = ep[:, 0:1] + np.arange(150)[None]
    spf = sp[np.minimum(first, T - 1)]
    pk = spf.max(1, keepdims=True); pk[pk == 0] = 1
    rtp = np.argmax(spf >= 0.25 * pk, axis=1).astype(float)
    prev_par = np.zeros(n); prev_perp = np.zeros(n)
    for i in range(n):
        j = tid[i] - 1
        if j >= 0:
            vv = tgt[ep_all[j, 0]] - cur[ep[i, 0]]; nv = np.linalg.norm(vv)
            if nv > 0:
                prev_par[i] = (vv / nv * Lo[i]).sum(); prev_perp[i] = (vv / nv * perp[i]).sum()
    cov = np.column_stack([peak_win, rtp, prev_par, prev_perp])
    return (cov - cov.mean(0)) / np.where(cov.std(0) > 0, cov.std(0), 1)


def array_feature(S, array, feature="sbp"):
    """Block-normalised feature ('sbp', 'tx_4_5', 'tx_3') of one array, bins x electrodes (float32)."""
    return blockwise_normalize_features(S["data"], array, feature).astype(np.float32)


def window_average(F, window):
    """Trial feature: mean of the feature over each trial's 300-ms window (non-finite values set to 0 first)."""
    return np.nan_to_num(F[window].astype(float)).mean(1)


def array_xy(S, array):
    el, earr = S["electrodes"], S["electrode_array"]
    return np.column_stack([np.asarray(el["x"], float)[earr == array], np.asarray(el["y"], float)[earr == array]])


def array_electrode_ids(S, array):
    return np.asarray(S["electrodes"]["electrode_id"]).astype(int)[S["electrode_array"] == array]
