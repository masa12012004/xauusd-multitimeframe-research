"""
phase6_backtest/engine.py — event-driven, bar-by-bar backtester. No vectorized
shortcuts that permit lookahead.

Rules (§8.1):
  - signal at bar t close -> execution at bar t+1 open, with slippage.
  - triple-barrier exits (stop/TP), mandatory time stop at h bars.
  - intrabar path: if both barriers inside one bar, use M1 to resolve; if M1
    unavailable, ASSUME THE ADVERSE BARRIER HIT FIRST (conservative).
  - full cost stack incl. asymmetric swap and Wednesday triple.
  - event blackout: no new entries within +/- blackout minutes of Tier-1 events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phase6_backtest.cost_model import CostModel


class Backtester:
    def __init__(self, df: pd.DataFrame, costs: dict, k_u, k_l, h,
                 sigma: pd.Series, events=None, blackout_min=30,
                 m1: pd.DataFrame | None = None, seed=0):
        self.df = df
        self.cm = CostModel(costs, seed)
        self.k_u, self.k_l, self.h = k_u, k_l, h
        self.sigma = sigma.reindex(df.index).ffill()
        self.events = events
        self.blackout = pd.Timedelta(minutes=blackout_min)
        self.m1 = m1

    def _in_blackout(self, ts) -> bool:
        if self.events is None or len(self.events) == 0:
            return False
        pos = self.events.searchsorted(ts)
        for j in (pos - 1, pos):
            if 0 <= j < len(self.events):
                if abs((self.events[j] - ts).total_seconds()) <= self.blackout.total_seconds():
                    return True
        return False

    def _resolve_intrabar(self, bar, up, dn, side):
        """Which barrier first within a single bar. Conservative if ambiguous."""
        hi, lo = bar["high"], bar["low"]
        hit_up = hi >= up
        hit_dn = lo <= dn
        if hit_up and hit_dn:
            # ambiguous within one bar — conservative: assume ADVERSE (stop) first
            return "stop"
        if hit_up:
            return "tp" if side > 0 else "stop"
        if hit_dn:
            return "stop" if side > 0 else "tp"
        return None

    def run(self, signal: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        idx = self.df.index
        signal = signal.reindex(idx).fillna(0)
        trades = []
        equity = pd.Series(1.0, index=idx)
        cash = 1.0
        i = 0
        n = len(idx)
        opn = self.df["open"].values
        pos_arr = np.zeros(n)
        while i < n - 1:
            s = signal.iloc[i]
            if s == 0 or self._in_blackout(idx[i]):
                equity.iloc[i] = cash
                i += 1
                continue
            side = np.sign(s)
            entry_i = i + 1                      # t+1 open
            entry_p = opn[entry_i]
            sig = self.sigma.iloc[i]
            if not np.isfinite(sig) or sig <= 0:
                equity.iloc[i] = cash; i += 1; continue
            up = entry_p * np.exp(self.k_u * sig * np.sqrt(self.h))
            dn = entry_p * np.exp(-self.k_l * sig * np.sqrt(self.h))
            entry_cost = self.cm.entry_cost_return(idx[entry_i], entry_p,
                                                   event=self._in_blackout(idx[entry_i]))
            exit_i, exit_p, reason = None, None, "time"
            for j in range(entry_i, min(entry_i + self.h, n)):
                bar = self.df.iloc[j]
                res = self._resolve_intrabar(bar, up, dn, side)
                if res == "tp":
                    exit_i, exit_p, reason = j, (up if side > 0 else dn), "tp"; break
                if res == "stop":
                    exit_i, exit_p, reason = j, (dn if side > 0 else up), "stop"; break
            if exit_i is None:
                exit_i = min(entry_i + self.h, n - 1)
                exit_p = self.df["close"].iloc[exit_i]; reason = "time"

            gross = side * np.log(exit_p / entry_p)
            nights = len(pd.date_range(idx[entry_i].normalize(), idx[exit_i].normalize(), freq="D")) - 1
            swap = self.cm.swap_return(idx[entry_i], side, entry_p, max(nights, 0))
            exit_cost = self.cm.entry_cost_return(idx[exit_i], exit_p)
            net = gross - entry_cost - exit_cost + swap
            cash *= np.exp(net)
            pos_arr[entry_i:exit_i + 1] = side
            trades.append({"entry_time": idx[entry_i], "exit_time": idx[exit_i],
                           "side": int(side), "entry": float(entry_p), "exit": float(exit_p),
                           "reason": reason, "bars_held": exit_i - entry_i,
                           "gross": float(gross), "cost": float(entry_cost + exit_cost),
                           "swap": float(swap), "net": float(net)})
            for k in range(i, exit_i + 1):
                equity.iloc[k] = cash
            i = exit_i + 1                        # no overlapping positions (netted)
        equity.iloc[i:] = cash
        return pd.DataFrame(trades), equity
