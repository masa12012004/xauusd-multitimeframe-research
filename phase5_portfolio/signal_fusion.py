"""
phase5_portfolio/signal_fusion.py — hierarchical multi-timeframe fusion.

D1/H4  -> regime posterior + directional bias + risk budget (PERMISSION only).
H1/M30 -> structural setup, direction, barrier placement.
M15/M5 -> entry timing / execution.

signal_final = signal_LTF · align(HTF_bias) · regime_confidence · (1 - uncertainty)
Trades against the D1/H4 regime are size-capped at 25% or blocked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def align_factor(ltf_side: pd.Series, htf_bias: pd.Series,
                 against_cap: float = 0.25) -> pd.Series:
    """1.0 when aligned, `against_cap` when against, 0.5 when HTF neutral."""
    htf = htf_bias.reindex(ltf_side.index).fillna(0)
    out = pd.Series(0.5, index=ltf_side.index)
    out[np.sign(ltf_side) == np.sign(htf)] = 1.0
    out[(np.sign(ltf_side) != np.sign(htf)) & (htf != 0)] = against_cap
    return out


def fuse(ltf_side: pd.Series, take_prob: pd.Series, htf_bias: pd.Series,
         regime_confidence: pd.Series, uncertainty: pd.Series,
         take_threshold: float = 0.5) -> pd.Series:
    take = (take_prob.reindex(ltf_side.index).fillna(0) > take_threshold).astype(float)
    align = align_factor(ltf_side, htf_bias)
    rc = regime_confidence.reindex(ltf_side.index).fillna(0.5).clip(0, 1)
    unc = uncertainty.reindex(ltf_side.index).fillna(0.0).clip(0, 1)
    signal = np.sign(ltf_side) * take * align * rc * (1 - unc)
    return signal.clip(-1, 1)
