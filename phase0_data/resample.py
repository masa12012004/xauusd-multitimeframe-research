"""
phase0_data/resample.py — canonical OHLCV resampling and higher-TF
reconstruction from a lower TF (used by the gate-failure playbook when
cross-TF reconciliation fails: trust the lower TF, rebuild the higher ones).
"""
from __future__ import annotations

import pandas as pd

PANDAS_FREQ = {"D1": "1D", "H4": "4h", "H1": "1h", "M30": "30min",
               "M15": "15min", "M5": "5min", "M1": "1min"}

OHLCV = {"open": "first", "high": "max", "low": "min", "close": "last",
         "tick_volume": "sum", "real_volume": "sum", "spread": "mean"}


def resample_ohlc(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    freq = PANDAS_FREQ[target_tf]
    agg = {k: v for k, v in OHLCV.items() if k in df.columns}
    # right-labeled, right-closed: bar timestamp = bar CLOSE time (causal)
    out = df.resample(freq, label="right", closed="right").agg(agg).dropna(subset=["close"])
    return out


def rebuild_higher_from_lower(low_df: pd.DataFrame, higher_tfs: list[str]) -> dict:
    return {tf: resample_ohlc(low_df, tf) for tf in higher_tfs}
