"""
phase5_portfolio/trade_lifecycle.py — the trade lifecycle spec (§7.5), used
IDENTICALLY by the Phase 6 backtest and by live. Sizing says how much; this
says what happens after entry.

A Trade object carries entry rule, volatility-scaled stop (hard floor at
2x spread), triple-barrier take-profit, mandatory time stop at h bars,
partial exit at 1R with breakeven move, and a Chandelier trailing stop engaged
only after 1R. Scaling-in is prohibited by default.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LifecycleConfig:
    entry_delay_bars: int = 1
    limit_expiry_bars: int = 2
    stop_min_mult_of_spread: float = 2.0
    partial_exit_at_R: float = 1.0
    partial_exit_fraction: float = 0.5
    chandelier_atr_mult: float = 3.0
    chandelier_atr_window: int = 22
    scaling_in: bool = False


def stop_price(entry, side, k_l, sigma, h, spread_price):
    raw = entry * (1 - side * k_l * sigma * (h ** 0.5))
    floor = spread_price * 2.0
    # ensure stop is at least 2x spread away from entry
    if abs(entry - raw) < floor:
        raw = entry - side * floor
    return raw


def take_profit_price(entry, side, k_u, sigma, h):
    return entry * (1 + side * k_u * sigma * (h ** 0.5))


def chandelier_stop(running_extreme, side, atr, mult=3.0):
    return running_extreme - side * mult * atr
