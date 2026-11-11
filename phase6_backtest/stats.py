"""
phase6_backtest/stats.py — performance metrics and the weekly analysis
(the user's stated focus), plus block-bootstrap Monte Carlo for the MaxDD
distribution (report the 95th percentile, not the historical one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.validation import (sharpe, max_drawdown, deflated_sharpe,
                               stationary_bootstrap, sharpe_per_obs)


def performance_metrics(equity: pd.Series, trades: pd.DataFrame, ppy: float,
                        n_trials: int = 1) -> dict:
    r = np.log(equity).diff().dropna()
    if len(r) < 2:
        return {"note": "insufficient data"}
    ann_ret = r.mean() * ppy
    ann_vol = r.std() * np.sqrt(ppy)
    sr = sharpe(r.values, ppy)
    downside = r[r < 0].std() * np.sqrt(ppy)
    sortino = ann_ret / downside if downside > 0 else 0.0
    mdd = abs(max_drawdown(equity.values))
    calmar = ann_ret / mdd if mdd > 0 else 0.0
    from scipy import stats as ss
    sk = float(ss.skew(r)) ; ku = float(ss.kurtosis(r, fisher=False))
    # per-observation units for PSR/DSR (annualised `sr` is for reporting)
    sr_obs = sharpe_per_obs(r.values)
    dsr = deflated_sharpe(sr_obs, len(r), sk, ku, n_trials, 1e-4)
    out = {
        "cagr": float(np.exp(ann_ret) - 1), "vol": float(ann_vol),
        "sharpe": float(sr), "deflated_sharpe": float(dsr) if np.isfinite(dsr) else 0.0,
        "sortino": float(sortino), "max_dd": float(mdd), "calmar": float(calmar),
        "skew": sk, "kurtosis": ku,
    }
    if len(trades):
        wins = trades[trades["net"] > 0]; losses = trades[trades["net"] <= 0]
        out.update({
            "n_trades": int(len(trades)),
            "hit_rate": float(len(wins) / len(trades)),
            "avg_win": float(wins["net"].mean()) if len(wins) else 0.0,
            "avg_loss": float(losses["net"].mean()) if len(losses) else 0.0,
            "profit_factor": float(wins["net"].sum() / abs(losses["net"].sum()))
                             if len(losses) and losses["net"].sum() != 0 else np.inf,
            "cost_pct_of_gross": float(trades["cost"].abs().sum() /
                                       (trades["gross"].abs().sum() + 1e-12)),
            "avg_bars_held": float(trades["bars_held"].mean()),
        })
    return out


def weekly_analysis(equity: pd.Series) -> dict:
    r = np.log(equity).diff().fillna(0)
    weekly = r.resample("W").sum()
    pos = (weekly > 0).mean()
    streak = _longest_negative_streak(weekly)
    return {
        "n_weeks": int(len(weekly)),
        "pct_positive_weeks": float(pos),
        "worst_week": float(weekly.min()) if len(weekly) else 0.0,
        "best_week": float(weekly.max()) if len(weekly) else 0.0,
        "longest_negative_streak": int(streak),
        "zero_trade_weeks": int((weekly == 0).sum()),
    }


def _longest_negative_streak(x: pd.Series) -> int:
    best = cur = 0
    for v in x:
        if v < 0:
            cur += 1; best = max(best, cur)
        else:
            cur = 0
    return best


def monte_carlo_maxdd(trade_returns: np.ndarray, n_boot=10000,
                      mean_block=5.0, seed=0) -> dict:
    """Block-bootstrap the trade sequence -> distribution of MaxDD.
    NOTE (§8.2): apply to UNGOVERNED returns; the governor is a deterministic
    overlay applied per resampled path afterward."""
    r = np.asarray(trade_returns, float); r = r[np.isfinite(r)]
    if len(r) < 20:
        return {"note": "too few trades"}
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    dds = np.empty(n_boot)
    n = len(r)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int); i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            i = rng.integers(n) if rng.random() < p else (i + 1) % n
        eq = np.cumprod(1 + r[idx])
        dds[b] = abs(max_drawdown(eq))
    return {"maxdd_median": float(np.median(dds)),
            "maxdd_p95": float(np.quantile(dds, 0.95)),
            "maxdd_p99": float(np.quantile(dds, 0.99))}


def breakdown(trades: pd.DataFrame) -> dict:
    if not len(trades):
        return {}
    t = trades.copy()
    t["year"] = pd.to_datetime(t["entry_time"]).dt.year
    t["hour"] = pd.to_datetime(t["entry_time"]).dt.hour
    return {
        "by_year": t.groupby("year")["net"].sum().round(4).to_dict(),
        "by_side": t.groupby("side")["net"].agg(["sum", "count"]).round(4).to_dict(),
        "by_reason": t.groupby("reason")["net"].agg(["sum", "count"]).to_dict(),
    }
