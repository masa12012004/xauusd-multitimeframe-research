"""
phase6_backtest/stress.py — historical stress windows and synthetic rough-vol
stress (Hurst shocked downward => rougher, more explosive short-term vol).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORICAL_WINDOWS = {
    "2020_covid":   ("2020-02-15", "2020-04-30"),
    "2022_rate_shock": ("2022-03-01", "2022-11-01"),
    "2023_banking": ("2023-03-01", "2023-05-01"),
    "2024_25_parabola": ("2024-09-01", "2025-05-01"),
}


def run_window(bt_factory, signal_factory, df, start, end):
    sub = df.loc[start:end]
    if len(sub) < 50:
        return {"note": "window not covered", "bars": len(sub)}
    bt = bt_factory(sub)
    sig = signal_factory(sub)
    trades, equity = bt.run(sig)
    from common.validation import max_drawdown, sharpe
    r = np.log(equity).diff().dropna().values
    return {"bars": len(sub), "n_trades": int(len(trades)),
            "return": float(equity.iloc[-1] - 1), "max_dd": float(abs(max_drawdown(equity.values))),
            "sharpe": float(sharpe(r))}
