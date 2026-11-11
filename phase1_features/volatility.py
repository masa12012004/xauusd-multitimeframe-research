"""
phase1_features/volatility.py — the core of the system.

Range estimators (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang),
realized vol, bipower variation & jump component, realized skew/kurtosis,
vol-of-vol, ATR, vol term structure, and rolling Hurst of log-RV increments
(rough-volatility diagnostic, expect H~0.1-0.15).

All windows are trailing/causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOG2 = np.log(2.0)


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def parkinson(high, low, window):
    hl = (np.log(high / low)) ** 2
    return np.sqrt(hl.rolling(window).mean() / (4 * LOG2))


def garman_klass(o, h, l, c, window):
    term = 0.5 * (np.log(h / l)) ** 2 - (2 * LOG2 - 1) * (np.log(c / o)) ** 2
    return np.sqrt(term.rolling(window).mean().clip(lower=0))


def rogers_satchell(o, h, l, c, window):
    term = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)
    return np.sqrt(term.rolling(window).mean().clip(lower=0))


def yang_zhang(o, h, l, c, window):
    log_ho = np.log(h / o); log_lo = np.log(l / o); log_co = np.log(c / o)
    log_oc = np.log(o / c.shift(1));
    rs = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co))
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    vo = log_oc.rolling(window).var()
    vc = log_co.rolling(window).var()
    vrs = rs.rolling(window).mean()
    return np.sqrt((vo + k * vc + (1 - k) * vrs).clip(lower=0))


def realized_vol(ret: pd.Series, window: int) -> pd.Series:
    return np.sqrt((ret ** 2).rolling(window).sum())


def bipower_variation(ret: pd.Series, window: int) -> pd.Series:
    mu1 = np.sqrt(2 / np.pi)
    ar = ret.abs()
    bv = (np.pi / 2) * (ar * ar.shift(1)).rolling(window).sum()
    return np.sqrt(bv.clip(lower=0))


def jump_component(ret: pd.Series, window: int) -> pd.Series:
    rv = (ret ** 2).rolling(window).sum()
    bv = (np.pi / 2) * (ret.abs() * ret.abs().shift(1)).rolling(window).sum()
    return (rv - bv).clip(lower=0)


def atr(h, l, c, window):
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def rolling_hurst_logrv(ret: pd.Series, rv_window=20, hurst_window=250) -> pd.Series:
    """Hurst of log-RV increments via q=2 scaling (rough-vol estimate)."""
    logrv = np.log(realized_vol(ret, rv_window).clip(lower=1e-12))
    dlogrv = logrv.diff()

    def _h(x):
        x = x[~np.isnan(x)]
        if len(x) < 30:
            return np.nan
        lags = [1, 2, 4, 8, 16]
        m = []
        for L in lags:
            d = x[L:] - x[:-L]
            m.append(np.mean(d ** 2))
        m = np.array(m)
        if np.any(m <= 0):
            return np.nan
        slope = np.polyfit(np.log(lags), np.log(m), 1)[0]
        return slope / 2.0

    return dlogrv.rolling(hurst_window).apply(_h, raw=True)


def build_volatility_features(df: pd.DataFrame,
                              windows=(5, 10, 20, 60)) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    ret = log_returns(c)
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    for w in windows:
        out[f"rv_{w}"] = realized_vol(ret, w)
        out[f"bv_{w}"] = bipower_variation(ret, w)
        out[f"jump_{w}"] = jump_component(ret, w)
        out[f"parkinson_{w}"] = parkinson(h, l, w)
        out[f"gk_{w}"] = garman_klass(o, h, l, c, w)
        out[f"rs_{w}"] = rogers_satchell(o, h, l, c, w)
        out[f"yz_{w}"] = yang_zhang(o, h, l, c, w)
        out[f"atr_{w}"] = atr(h, l, c, w)
        out[f"natr_{w}"] = atr(h, l, c, w) / c
        out[f"rskew_{w}"] = ret.rolling(w).skew()
        out[f"rkurt_{w}"] = ret.rolling(w).kurt()
    # vol term structure and vol-of-vol
    out["vol_term_5_60"] = out["rv_5"] / out["rv_60"].replace(0, np.nan)
    out["vol_of_vol_20"] = out["rv_20"].rolling(20).std()
    out["hurst_logrv"] = rolling_hurst_logrv(ret)
    return out
