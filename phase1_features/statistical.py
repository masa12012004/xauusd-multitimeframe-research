"""
phase1_features/statistical.py — returns & memory, autocorrelation, Hurst
(R/S & DFA), variance ratio (Lo-MacKinlay). All trailing/causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def multi_horizon_returns(close: pd.Series, horizons=(1, 2, 3, 5, 8, 13, 21)) -> pd.DataFrame:
    logc = np.log(close)
    out = pd.DataFrame(index=close.index)
    for h in horizons:
        out[f"logret_{h}"] = logc.diff(h)
    return out


def rolling_autocorr(ret: pd.Series, lags=range(1, 11), window=100) -> pd.DataFrame:
    """Vectorized rolling autocorrelation via rolling corr of ret vs ret.shift(L)."""
    out = pd.DataFrame(index=ret.index)
    for L in lags:
        out[f"acf_{L}"] = ret.rolling(window).corr(ret.shift(L))
    return out


def _strided_rolling(series: pd.Series, window: int, func, stride: int = 25) -> pd.Series:
    """Apply an expensive window function every `stride` bars, then ffill.
    Keeps causality (each value uses only its trailing window)."""
    vals = series.values
    idx = series.index
    out = np.full(len(series), np.nan)
    for i in range(window, len(series), stride):
        out[i] = func(vals[i - window:i])
    res = pd.Series(out, index=idx).ffill()
    return res


def hurst_rs(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 40:
        return np.nan
    N = len(x)
    ns = [N // k for k in (8, 4, 2, 1) if N // k >= 8]
    rs_vals = []
    for n in ns:
        chunks = N // n
        rss = []
        for i in range(chunks):
            seg = x[i * n:(i + 1) * n]
            z = seg - seg.mean()
            Z = np.cumsum(z)
            R = Z.max() - Z.min()
            S = seg.std(ddof=0)
            if S > 0:
                rss.append(R / S)
        if rss:
            rs_vals.append((n, np.mean(rss)))
    if len(rs_vals) < 2:
        return np.nan
    ns_, rs_ = zip(*rs_vals)
    return float(np.polyfit(np.log(ns_), np.log(rs_), 1)[0])


def dfa(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 40:
        return np.nan
    y = np.cumsum(x - x.mean())
    scales = [s for s in (4, 8, 16, 32, 64) if s < len(x) // 2]
    F = []
    for s in scales:
        segs = len(y) // s
        rms = []
        for i in range(segs):
            seg = y[i * s:(i + 1) * s]
            t = np.arange(s)
            coef = np.polyfit(t, seg, 1)
            fit = np.polyval(coef, t)
            rms.append(np.sqrt(np.mean((seg - fit) ** 2)))
        F.append(np.mean(rms))
    if len(F) < 2:
        return np.nan
    return float(np.polyfit(np.log(scales), np.log(F), 1)[0])


def variance_ratio(ret: pd.Series, q=5, window=120) -> pd.Series:
    def _vr(x):
        x = x[~np.isnan(x)]
        if len(x) < q + 10:
            return np.nan
        var1 = np.var(x, ddof=1)
        agg = np.convolve(x, np.ones(q), "valid")
        varq = np.var(agg, ddof=1) / q
        return varq / var1 if var1 > 0 else np.nan
    return ret.rolling(window).apply(_vr, raw=True)


def build_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    ret = np.log(c).diff()
    out = multi_horizon_returns(c)
    out = out.join(rolling_autocorr(ret, window=100))
    out["hurst_rs_250"] = _strided_rolling(ret, 250, hurst_rs, stride=25)
    out["dfa_250"] = _strided_rolling(ret, 250, dfa, stride=25)
    out["vr_5"] = _strided_rolling(ret, 120, lambda x: _vr_static(x, 5), stride=10)
    out["vr_10"] = _strided_rolling(ret, 250, lambda x: _vr_static(x, 10), stride=10)
    return out


def _vr_static(x, q):
    x = x[~np.isnan(x)]
    if len(x) < q + 10:
        return np.nan
    var1 = np.var(x, ddof=1)
    agg = np.convolve(x, np.ones(q), "valid")
    varq = np.var(agg, ddof=1) / q
    return varq / var1 if var1 > 0 else np.nan
