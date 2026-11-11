"""
phase5_portfolio/execution_model.py — Almgren-Chriss splitting, square-root
market-impact law, and the hour-of-day slippage model. At retail size on XAUUSD
impact is negligible, but it must be in the model so capacity is known before
scaling, not after.
"""
from __future__ import annotations

import numpy as np


def sqrt_impact(Q: float, ADV: float, sigma: float, Y: float = 0.5) -> float:
    """Square-root law: impact ≈ Y·sigma·sqrt(Q/ADV) in return units."""
    if ADV <= 0:
        return 0.0
    return float(Y * sigma * np.sqrt(max(Q, 0) / ADV))


def slippage_cents(hour: int, spread_by_hour: dict, event: bool,
                   slip_cfg: dict, rng=None) -> float:
    base = spread_by_hour.get(hour, spread_by_hour.get(str(hour), 20.0)) if spread_by_hour else 20.0
    if event:
        med, p95 = slip_cfg["event_median"], slip_cfg["event_p95"]
    else:
        med, p95 = slip_cfg["normal_median"], slip_cfg["normal_p95"]
    if rng is not None:  # fat-tailed draw between median and p95
        draw = med + (p95 - med) * abs(rng.standard_normal()) / 1.64
    else:
        draw = med
    return float(base / 2 + draw)


def almgren_chriss_schedule(total_qty: float, n_slices: int, risk_aversion: float,
                            sigma: float, eta: float) -> np.ndarray:
    """Trajectory of trade sizes (simplified AC): more front-loaded as risk
    aversion rises. Returns per-slice quantities summing to total_qty."""
    if n_slices <= 1:
        return np.array([total_qty])
    kappa = np.sqrt(risk_aversion * sigma ** 2 / max(eta, 1e-9))
    t = np.linspace(0, 1, n_slices + 1)
    holdings = total_qty * np.sinh(kappa * (1 - t)) / np.sinh(kappa)
    return np.abs(np.diff(holdings)) * np.sign(total_qty)
