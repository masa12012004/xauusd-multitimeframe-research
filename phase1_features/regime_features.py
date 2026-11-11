"""
phase1_features/regime_features.py — session structure, event proximity,
calendar effects, structural distance-to-swing, VWAP deviation, and
higher-timeframe trend state projected onto the lower TF (multi-TF alignment).

Fourier time-of-day features (smooth intraday effect) instead of raw hour dummies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def session_features(index: pd.DatetimeIndex, sessions: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    hour = index.hour + index.minute / 60.0
    for name, (start, end) in sessions.items():
        if start <= end:
            active = (hour >= start) & (hour < end)
        else:  # wraps midnight
            active = (hour >= start) | (hour < end)
        out[f"sess_{name}"] = active.astype(float)
    return out


def fourier_time_of_day(index: pd.DatetimeIndex, harmonics=3) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    frac = (index.hour * 60 + index.minute) / (24 * 60)
    for k in range(1, harmonics + 1):
        out[f"tod_sin_{k}"] = np.sin(2 * np.pi * k * frac)
        out[f"tod_cos_{k}"] = np.cos(2 * np.pi * k * frac)
    out["dow"] = index.dayofweek
    out["week_of_month"] = (index.day - 1) // 7
    return out


def event_proximity(index: pd.DatetimeIndex, events: pd.DataFrame) -> pd.DataFrame:
    """Minutes to next / since last Tier-1 event. events indexed by UTC ts."""
    out = pd.DataFrame(index=index)
    if events is None or events.empty:
        out["mins_to_event"] = np.nan
        out["mins_since_event"] = np.nan
        return out
    ev = events.index.values.astype("datetime64[ns]")
    idx = index.values.astype("datetime64[ns]")
    nxt = np.searchsorted(ev, idx, side="left")
    prv = nxt - 1
    to_ev = np.where(nxt < len(ev),
                     (ev[np.clip(nxt, 0, len(ev) - 1)] - idx) / np.timedelta64(1, "m"),
                     np.nan)
    since = np.where(prv >= 0,
                     (idx - ev[np.clip(prv, 0, len(ev) - 1)]) / np.timedelta64(1, "m"),
                     np.nan)
    out["mins_to_event"] = to_ev
    out["mins_since_event"] = since
    return out


def distance_to_swings(df: pd.DataFrame, atr: pd.Series, window=50) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    hh = df["high"].rolling(window).max()
    ll = df["low"].rolling(window).min()
    a = atr.replace(0, np.nan)
    out[f"dist_high_{window}"] = (df["close"] - hh) / a
    out[f"dist_low_{window}"] = (df["close"] - ll) / a
    return out


def vwap_deviation(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    vol = df.get("tick_volume", pd.Series(1.0, index=df.index)).replace(0, 1e-9)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df.index.floor("1D")
    cum_pv = (tp * vol).groupby(day).cumsum()
    cum_v = vol.groupby(day).cumsum()
    vwap = cum_pv / cum_v
    out["vwap_dev"] = (df["close"] - vwap) / vwap
    return out


def project_htf_trend(lower_index: pd.DatetimeIndex, htf_close: pd.Series,
                      fast=10, slow=50, prefix="htf") -> pd.DataFrame:
    """Project a higher-TF trend state (sign of EMA fast-slow) onto lower TF,
    forward-filled and shifted by one HTF bar to stay causal."""
    ema_f = htf_close.ewm(span=fast).mean()
    ema_s = htf_close.ewm(span=slow).mean()
    trend = np.sign(ema_f - ema_s).shift(1)  # causal: use last CLOSED htf bar
    proj = trend.reindex(lower_index, method="ffill")
    return pd.DataFrame({f"{prefix}_trend": proj}, index=lower_index)
