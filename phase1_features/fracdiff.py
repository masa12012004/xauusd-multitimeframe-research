"""
phase1_features/fracdiff.py — fractional differentiation (López de Prado).

Find the minimum d in [0,1] such that ADF rejects the unit root while retaining
maximum memory. Fixed-width window ("FFD") for a causal, stationary transform
that still remembers the price level.

CRITICAL (§0.6): the chosen d and the ADF are properties of a TRAINING window.
FracDiff is a PhaseComponent — fit(train) selects d; transform applies it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.utils import PhaseComponent


def frac_weights_ffd(d: float, thresh: float = 1e-4, max_size: int = 10000) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_size:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thresh:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])


MAX_FFD_WIDTH = 250          # FIXED — must not depend on the input length


def frac_diff_ffd(series: pd.Series, d: float, thresh: float = 1e-4,
                  max_width: int = MAX_FFD_WIDTH) -> pd.Series:
    """Fixed-width fractional differencing.

    The window width is a FIXED CONSTANT, never a fraction of the input length.
    An earlier version capped it at 25% of the series, which made the value at
    time t depend on how many bars existed AFTER t — a genuine lookahead that
    the Phase 1 shift test correctly flagged. FFD is already a truncation of
    the infinite weight series, so a fixed cap is the same approximation
    applied consistently.
    """
    w = frac_weights_ffd(d, thresh)
    if len(w) > max_width:
        w = w[-max_width:]                # keep the most recent (largest) weights
    width = len(w)
    if width > len(series) or width < 2:
        return pd.Series(index=series.index, dtype=float)
    vals = series.values.astype(float)
    out = np.full(len(series), np.nan)
    for i in range(width - 1, len(series)):
        out[i] = np.dot(w, vals[i - width + 1: i + 1])
    return pd.Series(out, index=series.index)


def _adf_pvalue(x: np.ndarray) -> float:
    """Lightweight ADF (no statsmodels): OLS of Δy on y_{t-1} + lags, t-stat vs
    MacKinnon 5% crit ~ -2.86. Returns an approximate p-value proxy in [0,1]."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 50:
        return 1.0
    dy = np.diff(x)
    ylag = x[:-1]
    lags = 5
    X = [ylag[lags:]]
    for L in range(1, lags + 1):
        X.append(dy[lags - L: -L])
    X = np.column_stack(X + [np.ones(len(ylag) - lags)])
    y = dy[lags:]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(sigma2 * xtx_inv[0, 0])
    tstat = beta[0] / se if se > 0 else 0.0
    # map t-stat to a monotone pseudo p-value around the -2.86 critical value
    return float(1.0 / (1.0 + np.exp(-(tstat + 2.86) * 1.5)))


class FracDiff(PhaseComponent):
    def __init__(self, d_grid, thresh=1e-4, adf_p=0.05):
        super().__init__()
        self.d_grid = d_grid
        self.thresh = thresh
        self.adf_p = adf_p
        self.d_ = None

    def fit(self, series: pd.Series, data_up_to=None):
        train = series if data_up_to is None else series[series.index <= data_up_to]
        logp = np.log(train.clip(lower=1e-9))
        chosen = self.d_grid[-1]
        for d in self.d_grid:
            fd = frac_diff_ffd(logp, d, self.thresh).dropna()
            if len(fd) < 100:
                continue
            p = _adf_pvalue(fd.values)
            if p < self.adf_p:      # rejects unit root -> stationary
                chosen = d
                break
        self.d_ = chosen
        self._train_window = (train.index.min(), train.index.max())
        self._params = {"d": float(chosen), "thresh": self.thresh}
        self._fitted = True
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        logp = np.log(series.clip(lower=1e-9))
        return frac_diff_ffd(logp, self.d_, self.thresh)
