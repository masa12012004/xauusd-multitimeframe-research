"""
phase3_baselines/l1_statistical.py — the benchmark signals everything must beat.

All return a position series in [-1, 1] at bar t usable at t+1 (causal, shifted).
Donchian/ATR breakout, Bollinger z mean-reversion (chop only), London opening-
range breakout, vol-scaled momentum, plus always-flat and buy-and-hold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _atr(df, window=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def donchian_breakout(df, window=20, regime=None):
    hh = df["high"].rolling(window).max().shift(1)
    ll = df["low"].rolling(window).min().shift(1)
    pos = pd.Series(0.0, index=df.index)
    pos[df["close"] > hh] = 1.0
    pos[df["close"] < ll] = -1.0
    pos = pos.replace(0, np.nan).ffill().fillna(0.0)
    if regime is not None:   # trade breakouts only in trending/high-vol regimes
        pos = pos.where(regime.reindex(pos.index).fillna(0) >= 1, 0.0)
    return pos.shift(1).fillna(0.0)


def bollinger_meanrev(df, window=20, k=2.0, chop_mask=None):
    c = df["close"]
    ma = c.rolling(window).mean()
    sd = c.rolling(window).std()
    z = (c - ma) / sd
    pos = pd.Series(0.0, index=df.index)
    pos[z > k] = -1.0
    pos[z < -k] = 1.0
    if chop_mask is not None:  # only in chop/low-vol regime
        pos = pos.where(chop_mask.reindex(pos.index).fillna(False), 0.0)
    return pos.shift(1).fillna(0.0)


def london_orb(df, or_hours=1):
    """London opening-range breakout (07:00 UTC). Long/short on break of the
    first hour's range; flat outside the London/NY window."""
    idx = df.index
    pos = pd.Series(0.0, index=idx)
    day = idx.floor("1D")
    london_start = 7
    in_or = (idx.hour >= london_start) & (idx.hour < london_start + or_hours)
    orh = df["high"].where(in_or).groupby(day).transform("max")
    orl = df["low"].where(in_or).groupby(day).transform("min")
    active = (idx.hour >= london_start + or_hours) & (idx.hour < 16)
    pos[active & (df["close"] > orh)] = 1.0
    pos[active & (df["close"] < orl)] = -1.0
    return pos.shift(1).fillna(0.0)


def vol_scaled_momentum(df, lookback=60, vol_window=20):
    c = df["close"]
    mom = np.sign(np.log(c) - np.log(c).shift(lookback))
    vol = np.log(c).diff().rolling(vol_window).std()
    scale = (vol.median() / vol).clip(0, 3).fillna(0)
    return (mom * scale).shift(1).fillna(0.0).clip(-1, 1)


def always_flat(df):
    return pd.Series(0.0, index=df.index)


def buy_and_hold(df):
    return pd.Series(1.0, index=df.index)


def nights_held(index: pd.DatetimeIndex) -> pd.Series:
    """Overnight rollovers between consecutive bars, with Wednesday counted
    triple (MT5 convention). Used to charge swap on HELD positions."""
    d = pd.Series(index.normalize(), index=index)
    nights = (d != d.shift()).astype(float)
    nights.iloc[0] = 0.0
    # Wednesday rollover carries 3x swap
    mult = np.where(index.dayofweek == 2, 3.0, 1.0)
    return nights * mult


def signal_returns(pos: pd.Series, df: pd.DataFrame, cost_per_turn: float,
                   swap_long_ret: float = 0.0, swap_short_ret: float = 0.0) -> pd.Series:
    """Net return of a position series, including OVERNIGHT SWAP.

    Swap matters enormously on retail gold (§7.6): a swap_long of -57.67 points
    is roughly -7%/yr on a permanently long position. Omitting it flatters
    buy-and-hold and every long-biased strategy, and is precisely how a system
    can look profitable gross and be negative net.

    swap_long_ret / swap_short_ret are per-night returns (signed: negative is
    a cost), i.e. swap_points * point / price.
    """
    ret = np.log(df["close"]).diff().reindex(pos.index).fillna(0.0)
    gross = pos * ret
    turnover = pos.diff().abs().fillna(0.0)
    nights = nights_held(pos.index)
    per_night = np.where(pos > 0, swap_long_ret,
                         np.where(pos < 0, swap_short_ret, 0.0))
    swap = pd.Series(per_night, index=pos.index) * nights * pos.abs()
    return gross - turnover * cost_per_turn + swap
