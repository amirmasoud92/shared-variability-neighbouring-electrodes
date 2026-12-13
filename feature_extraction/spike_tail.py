"""Spike-tail indices from threshold-crossing rates at six thresholds.

Gaussian level-crossing rule (Rice): for Gaussian noise of RMS sigma, downward crossings of -k sigma occur at a rate
proportional to exp(-k^2 / 2). Per electrode, from the rates (Hz) at -3, -3.5, ..., -5.5 sigma (columns RC):
  TI    tail index, log10((r4.5 + 0.01) / (r3 exp(-(4.5^2 - 3^2) / 2) + 0.01)): 0 for Gaussian noise, > 0 for a
        spike tail;
  slope least-squares slope of log(rate + 0.01) on k^2 / 2 over the six thresholds (Gaussian: -1);
  lr45  log10(r4.5 + 0.01).
Array-session values (electrodes with r3 > 0.5 Hz): medians, and the fraction of electrodes with TI > 1.
"""
import numpy as np

K = np.array([3, 3.5, 4, 4.5, 5, 5.5])
RC = ["r3", "r3_5", "r4", "r4_5", "r5", "r5_5"]


def electrode_indices(E):
    E = E.copy()
    E["TI"] = np.log10((E.r4_5 + 0.01) / (E.r3 * np.exp(-(4.5 ** 2 - 9) / 2) + 0.01))
    Y = np.log(E[RC].values + 0.01); x = K ** 2 / 2; xc = x - x.mean()
    E["slope"] = ((Y - Y.mean(1, keepdims=True)) * xc).sum(1) / (xc ** 2).sum()
    E["lr45"] = np.log10(E.r4_5 + 0.01)
    return E


def array_predictors(E):
    E = E[E.r3 > 0.5]
    return E.groupby(["session_id", "participant_id", "array"]).agg(
        TI=("TI", "median"), slope=("slope", "median"), lr45=("lr45", "median"),
        frac_ti1=("TI", lambda s: float((s > 1).mean())), n_el=("TI", "size")).reset_index()
