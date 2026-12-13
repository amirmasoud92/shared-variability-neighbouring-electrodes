"""Bootstrap procedures.

Session bootstrap: a participant's estimate (median over sessions of the session value) with its SE = SD (ddof 1)
  of the median over 4000 resamples of sessions with replacement; for T2 and T3 also the session mean with a 95%
  percentile interval from 2000 resamples. Sessions are treated as independent units.
Block bootstrap (macaque whole-session features): the session is cut into contiguous 30-s blocks (3000 bins of
  10 ms; an incomplete last block is dropped); per block, the sums needed for a correlation matrix are stored; 2000
  resamples of blocks with replacement; 90% percentile interval (Kunsch 1989).
Trial bootstrap (macaque grasp residuals): 1000 resamples of trials with replacement; 90% percentile interval.
"""
import numpy as np
import pandas as pd

BLOCK_BINS = 3000
N_BLOCK_BOOT = 2000
N_SESSION_BOOT = 4000
N_TRIAL_BOOT = 1000


def bootstrap_se(v, rng, n_boot=N_SESSION_BOOT, stat=np.median):
    """SD (ddof 1) of stat over resamples of v with replacement."""
    bs = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    return np.std(bs, ddof=1)


def participant_estimates(session_values, rng, n_boot=N_SESSION_BOOT, with_mean=True):
    """Per participant: median over sessions with bootstrap SE (and the mean with its SE).

    session_values: Series indexed by (participant_id, session_id). Resamples are drawn participant by
    participant, the medians before the means.
    """
    est = {}
    for p, v in session_values.groupby("participant_id"):
        v = v.dropna().values
        r = dict(med=np.median(v), se_med=bootstrap_se(v, rng, n_boot, np.median), n=len(v))
        if with_mean:
            r.update(mean=v.mean(), se_mean=bootstrap_se(v, rng, n_boot, np.mean))
        est[p] = r
    return pd.DataFrame(est).T


def session_mean_interval(v, rng, n_boot=2000, q=(2.5, 97.5)):
    """Session mean with a 95% percentile interval from resampling sessions."""
    bs = np.array([rng.choice(v, len(v)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(bs, list(q))
    return v.mean(), lo, hi


def block_sums(A, block=BLOCK_BINS):
    """Per-block sums and cross-products of A (bins x channels); returns (S1, S2, number of blocks)."""
    nblk = len(A) // block
    Ab = A[: nblk * block].reshape(nblk, block, A.shape[1])
    return Ab.sum(1), np.einsum("bti,btj->bij", Ab, Ab), nblk


def block_correlation(S1, S2, sel, block=BLOCK_BINS):
    """Correlation matrix from the selected blocks (with repetition) and the diagonal of their covariance."""
    s1 = S1[sel].sum(0); s2 = S2[sel].sum(0); n = block * len(sel)
    Cv = s2 / n - np.outer(s1 / n, s1 / n); dg = np.diag(Cv); dv = np.sqrt(np.clip(dg, 1e-30, None))
    return Cv / np.outer(dv, dv), dg


def block_draws(nblk, rng, n_boot=N_BLOCK_BOOT):
    return [rng.integers(0, nblk, nblk) for _ in range(n_boot)]


def block_near_far(S1, S2, sel, iu, near, far, block=BLOCK_BINS, drop_constant=True):
    """Near - far mean correlation from selected blocks; optionally without pairs whose channel is constant."""
    C, dg = block_correlation(S1, S2, sel, block)
    v = C[iu]
    if not drop_constant:
        return v[near].mean() - v[far].mean()
    ok = (dg[iu[0]] > 1e-20) & (dg[iu[1]] > 1e-20)
    return v[near & ok].mean() - v[far & ok].mean()


def percentile_interval(values, q=(5, 95), axis=None):
    """90% percentile interval."""
    return np.percentile(values, list(q), axis=axis)


def trial_bootstrap(R, statistic, rng, n_boot=N_TRIAL_BOOT):
    """statistic(R[resampled trials]) for n_boot resamples of the rows of R."""
    return [statistic(R[rng.integers(0, len(R), len(R))]) for _ in range(n_boot)]
