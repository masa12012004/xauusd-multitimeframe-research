"""
phase1_features/build_features.py — assemble the per-TF feature matrix from all
families, with causal HTF projection and (optional) signature features.

The build function is deterministic given the input frame — this is what the
leakage shift/shuffle tests recompute. FracDiff `d` is passed in (fit per fold
by the orchestrator) so the builder itself does no global fitting.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phase1_features import volatility as vol
from phase1_features import statistical as stat
from phase1_features import microstructure as micro
from phase1_features import regime_features as regf
from phase1_features.fracdiff import frac_diff_ffd

# higher-TF providers for projection
HTF_FOR = {"M15": ["H4", "D1"], "M5": ["H1", "H4"], "M30": ["H4", "D1"],
           "H1": ["H4", "D1"], "H4": ["D1"], "D1": []}


def build_feature_matrix(df: pd.DataFrame, tf: str, sessions: dict,
                         events: pd.DataFrame | None = None,
                         htf_closes: dict | None = None,
                         ticks: pd.DataFrame | None = None,
                         frac_d: float = 0.4,
                         with_signature: bool = False) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    # fracdiff of log-price (memory-preserving stationary series)
    feats["fracdiff_logp"] = frac_diff_ffd(np.log(df["close"].clip(lower=1e-9)), frac_d)
    # families
    feats = feats.join(vol.build_volatility_features(df))
    feats = feats.join(stat.build_statistical_features(df))
    feats = feats.join(micro.build_microstructure_features(df, ticks, tf))
    # regime/session/calendar
    feats = feats.join(regf.session_features(df.index, sessions))
    feats = feats.join(regf.fourier_time_of_day(df.index))
    if events is not None:
        feats = feats.join(regf.event_proximity(df.index, events))
    atr20 = feats.get("atr_20", vol.atr(df["high"], df["low"], df["close"], 20))
    feats = feats.join(regf.distance_to_swings(df, atr20))
    feats = feats.join(regf.vwap_deviation(df))
    # HTF projection (multi-timeframe alignment)
    if htf_closes:
        for htf in HTF_FOR.get(tf, []):
            if htf in htf_closes:
                feats = feats.join(regf.project_htf_trend(
                    df.index, htf_closes[htf], prefix=f"{htf.lower()}"))
    if with_signature and tf in ("M5", "M15"):
        from phase1_features.signature import signature_features
        feats = feats.join(signature_features(df, window=30))
    return feats.replace([np.inf, -np.inf], np.nan)
