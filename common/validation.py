"""
common/validation.py — walk-forward, purged CPCV, and the statistics that
gate model promotion: Deflated Sharpe, PBO, stationary bootstrap.

References: López de Prado (2018) Advances in Financial ML; Bailey & LdP
(Deflated Sharpe Ratio); Politis & Romano (stationary bootstrap).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Walk-forward split generators
# --------------------------------------------------------------------------
@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def anchored_walkforward(index: pd.DatetimeIndex, n_folds: int = 8,
                         min_train_frac: float = 0.4) -> list[Fold]:
    """Expanding train, rolling OOS window. Retrain each fold."""
    index = index.sort_values()
    n = len(index)
    start = int(n * min_train_frac)
    step = max(1, (n - start) // n_folds)
    folds = []
    cur = start
    while cur + step <= n:
        folds.append(Fold(index[0], index[cur - 1], index[cur],
                          index[min(cur + step, n) - 1]))
        cur += step
    return folds


def rolling_walkforward(index: pd.DatetimeIndex, train_frac: float = 0.3,
                        n_folds: int = 8) -> list[Fold]:
    index = index.sort_values()
    n = len(index)
    tw = int(n * train_frac)
    step = max(1, (n - tw) // n_folds)
    folds = []
    cur = tw
    while cur + step <= n:
        folds.append(Fold(index[cur - tw], index[cur - 1], index[cur],
                          index[min(cur + step, n) - 1]))
        cur += step
    return folds


# --------------------------------------------------------------------------
# Purged K-Fold + embargo  (labels have a horizon → overlap must be purged)
# --------------------------------------------------------------------------
def purged_kfold_indices(t1: pd.Series, n_splits: int = 8,
                         embargo_pct: float = 0.02) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """t1: Series indexed by event-start time, value = label end time.
    Yields (train_idx, test_idx) positional arrays with purge + embargo."""
    t1 = t1.sort_index()
    idx = np.arange(len(t1))
    test_splits = np.array_split(idx, n_splits)
    embargo = int(len(t1) * embargo_pct)
    times = t1.index
    for test_idx in test_splits:
        test_start = times[test_idx[0]]
        test_end = t1.iloc[test_idx].max()
        train_mask = np.ones(len(t1), dtype=bool)
        train_mask[test_idx] = False
        # purge: drop training labels overlapping the test window
        for i in idx:
            if not train_mask[i]:
                continue
            if (t1.index[i] <= test_end) and (t1.iloc[i] >= test_start):
                train_mask[i] = False
        # embargo after test block
        emb_end = min(test_idx[-1] + embargo, len(t1) - 1)
        train_mask[test_idx[-1] + 1: emb_end + 1] = False
        yield idx[train_mask], test_idx


def cpcv_paths(t1: pd.Series, n_groups: int = 8, n_test: int = 2,
               embargo_pct: float = 0.02):
    """Combinatorial Purged CV. Returns list of (train_idx, test_idx, path_id).
    C(n_groups, n_test) combinations → distribution of backtest paths."""
    t1 = t1.sort_index()
    idx = np.arange(len(t1))
    groups = np.array_split(idx, n_groups)
    embargo = int(len(t1) * embargo_pct)
    out = []
    for pid, combo in enumerate(itertools.combinations(range(n_groups), n_test)):
        test_idx = np.concatenate([groups[g] for g in combo])
        test_idx.sort()
        test_start, test_end = t1.index[test_idx[0]], t1.iloc[test_idx].max()
        train_mask = np.ones(len(t1), dtype=bool)
        train_mask[test_idx] = False
        for i in idx:
            if train_mask[i] and (t1.index[i] <= test_end) and (t1.iloc[i] >= test_start):
                train_mask[i] = False
        for g in combo:
            hi = min(groups[g][-1] + embargo, len(t1) - 1)
            train_mask[groups[g][-1] + 1: hi + 1] = False
        out.append((idx[train_mask], test_idx, pid))
    return out


# --------------------------------------------------------------------------
# Performance statistics
# --------------------------------------------------------------------------
def events_per_year(index: pd.DatetimeIndex) -> float:
    """Annualisation factor for PER-TRADE returns.

    Per-trade returns must be annualised by TRADES per year, not BARS per year.
    Using bars/year on a trade-indexed series inflates Sharpe by
    sqrt(bars/trades) — e.g. 1512 bars vs 625 trades = 1.56x — which is exactly
    how a noise strategy comes to report Sharpe ~8."""
    if len(index) < 2:
        return 1.0
    years = (index.max() - index.min()).total_seconds() / (365.25 * 24 * 3600)
    if years <= 0:
        return 1.0
    return float(len(index) / years)


def non_overlapping_mask(t1: pd.Series) -> np.ndarray:
    """Greedy selection of non-overlapping trades: take a trade, then skip
    every event starting before it closes.

    Triple-barrier labels with CUSUM sampling overlap heavily (a new event can
    fire every few bars while a trade is held for h bars), so the same price
    move is counted several times. Treating those as independent bets
    overstates both the effective sample size and the Sharpe ratio. Phase 6's
    engine holds one position at a time, so this makes the Phase 4 selection
    metric measure the strategy Phase 6 actually executes."""
    t1 = t1.sort_index()
    keep = np.zeros(len(t1), dtype=bool)
    free_from = None
    for i, (t0, tend) in enumerate(t1.items()):
        if free_from is None or t0 >= free_from:
            keep[i] = True
            free_from = tend
    return keep


def sharpe(returns: np.ndarray, periods_per_year: float = 252) -> float:
    r = np.asarray(returns, float)
    r = r[~np.isnan(r)]
    if r.std(ddof=1) == 0 or len(r) < 2:
        return 0.0
    return r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_per_obs(returns: np.ndarray) -> float:
    """Sharpe in PER-OBSERVATION units (no annualisation) — the form the
    PSR/DSR formulas require."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1))


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float,
                         sr_benchmark: float = 0.0) -> float:
    """PSR: P(true SR > benchmark). Bailey & López de Prado.

    IMPORTANT — UNITS: `sr` and `sr_benchmark` must be **per-observation**
    Sharpe ratios, consistent with the `n` observations used to estimate them.
    Passing an ANNUALISED Sharpe together with n observations inflates the
    z-score by ~sqrt(periods_per_year), which saturates PSR at 1.0 (and makes
    DSR collapse to 0.0 the moment the deflated benchmark exceeds it). That
    makes the statistic bimodal and useless. Use `sharpe_per_obs()`.
    """
    if n < 2:
        return np.nan
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    if denom <= 0:
        return np.nan
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / denom
    return float(stats.norm.cdf(z))


def deflated_sharpe(sr: float, n: int, skew: float, kurt: float,
                    n_trials: int, sr_variance: float) -> float:
    """DSR: PSR against a benchmark inflated by multiple testing.
    sr_variance = variance of the SRs across the n_trials configurations."""
    if n_trials < 1 or sr_variance <= 0:
        return probabilistic_sharpe(sr, n, skew, kurt, 0.0)
    emc = 0.5772156649  # Euler-Mascheroni
    z1 = stats.norm.ppf(1 - 1.0 / max(n_trials, 2))
    z2 = stats.norm.ppf(1 - 1.0 / (max(n_trials, 2) * np.e))
    sr0 = np.sqrt(sr_variance) * ((1 - emc) * z1 + emc * z2)
    return probabilistic_sharpe(sr, n, skew, kurt, sr0)


def pbo(oos_by_path: np.ndarray, is_by_path: np.ndarray) -> float:
    """Probability of Backtest Overfitting via CPCV path ranks.
    Fraction of paths where the IS-best config underperforms OOS median."""
    oos_by_path = np.asarray(oos_by_path)
    is_by_path = np.asarray(is_by_path)
    if oos_by_path.ndim == 1:  # single config → undefined, return 0
        return 0.0
    logits = []
    n_paths, n_cfg = oos_by_path.shape
    for p in range(n_paths):
        best_is = np.argmax(is_by_path[p])
        oos_rank = stats.rankdata(oos_by_path[p])[best_is] / n_cfg
        oos_rank = min(max(oos_rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(oos_rank / (1 - oos_rank)))
    logits = np.asarray(logits)
    return float(np.mean(logits <= 0))


def stationary_bootstrap(x: np.ndarray, n_boot: int = 1000,
                         mean_block: float = 20.0, seed: int = 0) -> np.ndarray:
    """Politis-Romano stationary bootstrap. Returns bootstrap means."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    n = len(x)
    p = 1.0 / mean_block
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            if rng.random() < p:
                i = rng.integers(n)
            else:
                i = (i + 1) % n
        out[b] = x[idx].mean()
    return out


def max_drawdown(equity: np.ndarray) -> float:
    equity = np.asarray(equity, float)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(dd.min())
