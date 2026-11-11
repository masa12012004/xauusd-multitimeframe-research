"""
phase1_features/microstructure.py — bar-level microstructure proxies and,
where ticks exist, spread/imbalance features. Corwin-Schultz & Roll spread
estimators, Amihud illiquidity, Kyle-lambda proxy, tick-rule order flow,
and a simple Hawkes branching-ratio estimate on large-move events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def corwin_schultz_spread(high, low, window=20):
    """High-low spread estimator (Corwin & Schultz 2012), rolling median."""
    hl = np.log(high / low) ** 2
    beta = hl.rolling(2).sum()
    gamma = (np.log(high.rolling(2).max() / low.rolling(2).min())) ** 2
    a = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))
    spread = 2 * (np.exp(a) - 1) / (1 + np.exp(a))
    return spread.clip(lower=0).rolling(window).median()


def roll_spread(close, window=50):
    ret = close.diff()
    cov = ret.rolling(window).apply(lambda x: np.cov(x[1:], x[:-1])[0, 1]
                                    if len(x) > 2 else np.nan, raw=True)
    return 2 * np.sqrt((-cov).clip(lower=0))


def amihud_illiquidity(close, volume, window=20):
    ret = np.log(close).diff().abs()
    return (ret / volume.replace(0, np.nan)).rolling(window).mean()


def kyle_lambda(close, volume, window=50):
    """Rolling slope of |ret| on |signed volume| (price-impact proxy)."""
    ret = np.log(close).diff()
    aret = ret.abs()
    sv = (np.sign(ret) * volume).abs()
    cov = aret.rolling(window).cov(sv)
    var = sv.rolling(window).var()
    return cov / var.replace(0, np.nan)


def tick_rule_flow(close, window=20):
    d = np.sign(close.diff()).replace(0, np.nan).ffill().fillna(0)
    return d.rolling(window).mean()  # signed order-flow proxy in [-1,1]


def hawkes_branching(ret: pd.Series, window=250, thresh_sigma=3.0):
    """Crude self-excitation proxy: fraction of large moves followed within
    a short lag by another large move (branching-ratio surrogate)."""
    vol = ret.rolling(50).std()
    large = (ret.abs() > thresh_sigma * vol).astype(float)
    follow = large.shift(1).rolling(3).max()
    return (large * follow).rolling(window).mean()


def build_microstructure_features(df: pd.DataFrame,
                                  ticks: pd.DataFrame | None = None,
                                  tf: str = "M15") -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    vol = df.get("tick_volume", pd.Series(1.0, index=df.index))
    ret = np.log(c).diff()
    out = pd.DataFrame(index=df.index)
    out["cs_spread"] = corwin_schultz_spread(h, l)
    out["roll_spread"] = roll_spread(c)
    out["amihud"] = amihud_illiquidity(c, vol)
    out["kyle_lambda"] = kyle_lambda(c, vol)
    out["tick_flow_20"] = tick_rule_flow(c, 20)
    out["hawkes_branch"] = hawkes_branching(ret)
    out["vol_imbalance"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    # tick-derived spread level/z-score (aligned to bar close)
    if ticks is not None and not ticks.empty and "spread_cents" in ticks:
        s = ticks["spread_cents"].reindex(df.index, method="ffill")
        out["spread_cents"] = s
        out["spread_z"] = (s - s.rolling(200).mean()) / s.rolling(200).std()
    return out
