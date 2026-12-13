"""Summaries across participants.

Random effects (participant estimates y with standard errors se): DerSimonian & Laird (1986) tau^2; Hartung & Knapp
(2001) 95% interval with t(k - 1); 95% prediction interval mu +- t(k - 2) sqrt(tau^2 + se_HK^2); I^2 = (Q - (k - 1)) / Q.
Participant t summary: mean of participant values with a 95% t interval, number positive and the exact two-sided sign
test.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats


def random_effects(y, se):
    """Returns (mu, lo, hi, tau, prediction lo, prediction hi, I^2)."""
    w = 1 / se ** 2; k = len(y); mfe = (w * y).sum() / w.sum(); Q = (w * (y - mfe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (se ** 2 + tau2)
    mu = (ws * y).sum() / ws.sum(); sehk = math.sqrt((ws * (y - mu) ** 2).sum() / ((k - 1) * ws.sum()))
    t1, t2 = stats.t.ppf(0.975, k - 1), stats.t.ppf(0.975, k - 2); pi = math.sqrt(tau2 + sehk ** 2)
    i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return mu, mu - t1 * sehk, mu + t1 * sehk, math.sqrt(tau2), mu - t2 * pi, mu + t2 * pi, i2


def t_summary(pm, direction=">"):
    """Mean of participant values with 95% t interval, median, count in the stated direction and sign-test p."""
    pm = pd.Series(pm).dropna(); m = len(pm)
    if m == 0:
        return None
    k = int((pm > 0).sum() if direction == ">" else (pm < 0).sum())
    ci = (stats.t.interval(0.95, m - 1, loc=pm.mean(), scale=pm.std(ddof=1) / np.sqrt(m)) if m > 1
          else (np.nan, np.nan))
    return dict(mean=pm.mean(), lo=ci[0], hi=ci[1], median=pm.median(), k=k, m=m,
                sign_p=stats.binomtest(k, m, 0.5).pvalue)
