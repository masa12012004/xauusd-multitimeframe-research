"""
phase5_portfolio/position_sizing.py — layered sizing where each layer can only
REDUCE size: vol targeting -> fractional Kelly -> uncertainty scaling ->
regime scalar -> drawdown governor -> broker rounding.
"""
from __future__ import annotations

import numpy as np


def vol_target_size(sigma_forecast_annual: float, target_annual: float) -> float:
    if sigma_forecast_annual <= 0:
        return 0.0
    return float(np.clip(target_annual / sigma_forecast_annual, 0.0, 3.0))


def fractional_kelly(edge: float, variance: float, fraction: float = 0.25) -> float:
    """f* = edge / variance, then take a fraction of it. Full Kelly on estimated
    params has ~50% DD expectation, so 0.2-0.3x is used."""
    if variance <= 0:
        return 0.0
    f_star = edge / variance
    return float(np.clip(fraction * f_star, -1.0, 1.0))


def uncertainty_scale(epistemic_uncertainty_norm: float) -> float:
    return float(np.clip(1.0 - epistemic_uncertainty_norm, 0.0, 1.0))


def regime_scalar(regime_confidence: float, stress: bool) -> float:
    s = float(np.clip(regime_confidence, 0.0, 1.0))
    return min(s, 0.3) if stress else s


def broker_round(size_lots: float, volume_min: float, volume_step: float,
                 volume_max: float | None) -> float:
    if size_lots < volume_min:
        return 0.0
    steps = np.floor(size_lots / volume_step)
    v = steps * volume_step
    if volume_max:
        v = min(v, volume_max)
    return float(round(v, 8))


def compose_size(base_notional_fraction, sigma_ann, target_ann, edge, variance,
                 kelly_fraction, epistemic_unc, regime_conf, stress, dd, dd_sched):
    from phase5_portfolio.risk_engine import dd_governor_multiplier
    s = base_notional_fraction
    s = min(s, vol_target_size(sigma_ann, target_ann))
    s *= abs(fractional_kelly(edge, variance, kelly_fraction))
    s *= uncertainty_scale(epistemic_unc)
    s *= regime_scalar(regime_conf, stress)
    s *= dd_governor_multiplier(dd, dd_sched)
    return float(np.clip(s, 0.0, 1.0))
