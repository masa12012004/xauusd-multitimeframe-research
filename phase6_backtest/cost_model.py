"""
phase6_backtest/cost_model.py — full cost stack from measured Phase 0 values:
time-varying spread (by hour), commission, fat-tailed slippage, and asymmetric
overnight swap (gold longs are materially negative) with Wednesday triple swap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class CostModel:
    def __init__(self, costs: dict, seed: int = 0):
        self.c = costs
        self.rng = np.random.default_rng(seed)
        self.point = costs["instrument"]["point"]
        self.spread_by_hour = costs["spread_cents"].get("by_hour", {})
        self.slip = costs["slippage_cents"]
        self.commission = costs["commission"]["per_lot_round_trip_usd"]
        self.swap_long = costs["instrument"].get("swap_long") or -5.0
        self.swap_short = costs["instrument"].get("swap_short") or 0.5

    def spread_cents(self, ts: pd.Timestamp) -> float:
        h = ts.hour
        return self.spread_by_hour.get(h, self.spread_by_hour.get(str(h),
               self.c["spread_cents"]["fallback_median"]))

    def entry_cost_return(self, ts, price, event=False) -> float:
        """Half-spread + slippage as a fraction of price (one side)."""
        base = self.spread_cents(ts) / 2.0
        if event:
            slip = self.slip["event_median"] + (self.slip["event_p95"] - self.slip["event_median"]) \
                   * abs(self.rng.standard_normal()) / 1.64
        else:
            slip = self.slip["normal_median"] + (self.slip["normal_p95"] - self.slip["normal_median"]) \
                   * abs(self.rng.standard_normal()) / 1.64
        return (base + slip) * self.point / price

    def swap_return(self, ts, side, price, nights=1) -> float:
        """Overnight swap in return units. Wednesday carries triple swap."""
        pts = self.swap_long if side > 0 else self.swap_short
        mult = 3 if ts.dayofweek == 2 else 1     # Wednesday triple
        return pts * self.point / price * mult * nights
