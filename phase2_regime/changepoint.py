"""
phase2_regime/changepoint.py — Bayesian Online Change-Point Detection
(Adams-MacKay, 2007) on the log-RV series, plus a CUSUM filter that also
serves as the Phase 4 event-sampling mechanism.

BOCPD run-length posterior -> a real-time "how stable is the current regime"
signal (expected run length). Everything is causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def bocpd_gaussian(x: np.ndarray, hazard: float = 1 / 250.0,
                   mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0) -> np.ndarray:
    """Returns expected run length at each t (Student-t predictive, NIG prior)."""
    x = np.asarray(x, float)
    x = np.nan_to_num(x)
    T = len(x)
    R = np.zeros((T + 1, T + 1))
    R[0, 0] = 1.0
    mu = np.array([mu0]); kappa = np.array([kappa0])
    alpha = np.array([alpha0]); beta = np.array([beta0])
    exp_rl = np.zeros(T)
    for t in range(1, T + 1):
        xt = x[t - 1]
        # Student-t predictive prob
        scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
        df = 2 * alpha
        z = (xt - mu) / scale
        logc = (np.log(np.pi * df) / -2 + _lgamma((df + 1) / 2) - _lgamma(df / 2)
                - np.log(scale))
        predprob = np.exp(logc - (df + 1) / 2 * np.log(1 + z ** 2 / df))
        growth = R[:t, t - 1] * predprob * (1 - hazard)
        cp = np.sum(R[:t, t - 1] * predprob * hazard)
        R[1:t + 1, t] = growth
        R[0, t] = cp
        R[:t + 1, t] /= (R[:t + 1, t].sum() + 1e-300)
        # update sufficient stats — all derived from the OLD arrays, then prepend priors
        new_mu = (kappa * mu + xt) / (kappa + 1)
        new_beta = beta + (kappa * (xt - mu) ** 2) / (2 * (kappa + 1))
        mu = np.append(mu0, new_mu)
        beta = np.append(beta0, new_beta)
        kappa = np.append(kappa0, kappa + 1)
        alpha = np.append(alpha0, alpha + 0.5)
        exp_rl[t - 1] = np.dot(np.arange(t + 1), R[:t + 1, t])
    return exp_rl


def _lgamma(x):
    from scipy.special import gammaln
    return gammaln(x)


def cusum_filter(series: pd.Series, threshold_sigma: float = 1.0) -> pd.DatetimeIndex:
    """Symmetric CUSUM on a (preferably fracdiff) series. Returns event times.
    threshold scales with a rolling std of increments."""
    diff = series.diff().dropna()
    vol = diff.rolling(100, min_periods=20).std().bfill()
    thr = threshold_sigma * vol
    s_pos = s_neg = 0.0
    events = []
    for t, d in diff.items():
        h = thr.loc[t]
        s_pos = max(0.0, s_pos + d)
        s_neg = min(0.0, s_neg + d)
        if s_pos > h:
            s_pos = 0.0; events.append(t)
        elif s_neg < -h:
            s_neg = 0.0; events.append(t)
    return pd.DatetimeIndex(events)


def vol_tercile_regime(rv: pd.Series, window: int = 250) -> pd.Series:
    """Simple, robust regime: rolling tercile of realized vol (0=low,1=mid,2=high).
    Often the single best regime signal — the L1 baseline."""
    q1 = rv.rolling(window).quantile(0.33)
    q2 = rv.rolling(window).quantile(0.67)
    reg = pd.Series(1, index=rv.index)
    reg[rv <= q1] = 0
    reg[rv >= q2] = 2
    return reg
