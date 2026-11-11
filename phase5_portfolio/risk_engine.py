"""
phase5_portfolio/risk_engine.py — EVT/POT tail risk, CVaR, and the drawdown
governor. Gold tails are fat; the Gaussian VaR understates them 2-3x, so we fit
a Generalized Pareto to the loss tail (peaks-over-threshold).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def cvar(returns: np.ndarray, alpha: float = 0.975) -> float:
    r = np.asarray(returns, float); r = r[np.isfinite(r)]
    if len(r) < 20:
        return 0.0
    var = np.quantile(r, 1 - alpha)
    tail = r[r <= var]
    return float(tail.mean()) if len(tail) else float(var)


def evt_pot_tail(returns: np.ndarray, threshold_q: float = 0.95):
    """Fit GPD to losses beyond a high threshold; return shape/scale and the
    EVT VaR/ES at 99%."""
    r = np.asarray(returns, float); r = r[np.isfinite(r)]
    losses = -r[r < 0]
    if len(losses) < 50:
        return {"fit": False}
    u = np.quantile(losses, threshold_q)
    exc = losses[losses > u] - u
    if len(exc) < 20:
        return {"fit": False}
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    n, nu = len(losses), len(exc)
    def evt_var(p):
        return u + beta / xi * ((n / nu * (1 - p)) ** (-xi) - 1) if xi != 0 else u
    var99 = evt_var(0.99)
    es99 = (var99 + beta - xi * u) / (1 - xi) if xi < 1 else var99
    return {"fit": True, "xi": float(xi), "beta": float(beta),
            "threshold": float(u), "evt_var99": float(var99), "evt_es99": float(es99)}


def dd_governor_multiplier(current_dd: float, schedule: dict) -> float:
    """Piecewise size reduction as drawdown approaches the limit.
    schedule keys are DD thresholds -> size multiplier."""
    mult = 1.0
    for thr in sorted(float(k) for k in schedule):
        if current_dd >= thr:
            mult = schedule[thr] if thr in schedule else schedule[str(thr)]
    return float(mult)


def running_drawdown(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    return (peak - equity) / peak
