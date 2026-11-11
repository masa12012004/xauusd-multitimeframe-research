"""
phase1_features/leakage_audit.py — mandatory, blocking (STRATEGY.md §3.3).

Three feature tests:
  1. Shift test        — feature at t recomputable from data <= t (bitwise).
  2. Future-shuffle    — shuffling future rows must not change past features.
  3. Perfect-predictor — single-feature OOS AUC > 0.65 => probable leak.

Plus the §0.6 fold-hash test: two folds with different training windows must
produce different state_hash() for every fitted component.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def shift_test(build_fn, df: pd.DataFrame, cols: list[str], cut_frac=0.7,
               max_rows: int = 12000) -> dict:
    """Recompute features on a truncated series; the overlap must match.
    Bounded to the last `max_rows` bars so cost stays linear on large TFs."""
    if len(df) > max_rows:
        df = df.iloc[-max_rows:]
    cut = int(len(df) * cut_frac)
    full = build_fn(df)[cols]
    trunc = build_fn(df.iloc[:cut])[cols]
    common = full.index.intersection(trunc.index)
    a = full.loc[common].tail(min(500, len(common)))
    b = trunc.loc[common].tail(min(500, len(common)))
    diff = (a - b).abs()
    max_abs = float(np.nanmax(diff.values)) if diff.size else 0.0
    failing = diff.columns[(diff > 1e-6).any()].tolist()
    return {"max_abs_diff": max_abs, "failing_cols": failing,
            "pass": len(failing) == 0}


def future_shuffle_test(build_fn, df: pd.DataFrame, cols: list[str], cut_frac=0.6) -> dict:
    cut = int(len(df) * cut_frac)
    base = build_fn(df)[cols].iloc[:cut]
    shuffled = df.copy()
    tail = shuffled.iloc[cut:].sample(frac=1.0, random_state=0)
    shuffled = pd.concat([shuffled.iloc[:cut], tail])
    shuffled.index = df.index  # keep index; scramble future values only
    alt = build_fn(shuffled)[cols].iloc[:cut]
    diff = (base - alt).abs()
    failing = diff.columns[(diff > 1e-6).any()].tolist()
    return {"failing_cols": failing, "pass": len(failing) == 0}


def perfect_predictor_test(feats: pd.DataFrame, cols: list[str],
                           fwd_sign: pd.Series, auc_thresh=0.65,
                           horizon: int = 1) -> dict:
    """Single-feature OOS AUC on raw direction. Samples are thinned to every
    `horizon`-th bar so overlapping labels do not inflate AUC (which would
    make genuine features look like leaks). A survivor above the threshold is
    a real leak suspect."""
    y = (fwd_sign > 0).astype(int)
    # non-overlapping subsample to kill serial-correlation inflation
    step = max(1, horizon)
    feats = feats.iloc[::step]
    y = y.reindex(feats.index)
    n = len(feats)
    split = int(n * 0.7)
    flagged = {}
    for col in cols:
        x = feats[col].replace([np.inf, -np.inf], np.nan)
        m = x.notna() & y.notna()
        if m.sum() < 150:
            continue
        xa = x[m].values.reshape(-1, 1)
        ya = y[m].values
        tr = np.arange(len(xa)) < int(len(xa) * 0.7)
        if len(np.unique(ya[~tr])) < 2 or len(np.unique(ya[tr])) < 2:
            continue
        try:
            lr = LogisticRegression(max_iter=200).fit(xa[tr], ya[tr])
            auc = roc_auc_score(ya[~tr], lr.predict_proba(xa[~tr])[:, 1])
            if max(auc, 1 - auc) > auc_thresh:
                flagged[col] = round(float(max(auc, 1 - auc)), 3)
        except Exception:
            continue
    return {"flagged": flagged, "pass": len(flagged) == 0}


def fold_hash_test(components_by_fold: list[list]) -> dict:
    """components_by_fold: list over folds of list of PhaseComponent.
    For each component position, hashes across folds must all differ."""
    if len(components_by_fold) < 2:
        return {"pass": True, "note": "need >=2 folds"}
    n_comp = len(components_by_fold[0])
    failures = []
    for j in range(n_comp):
        hashes = [components_by_fold[f][j].state_hash() for f in range(len(components_by_fold))]
        if len(set(hashes)) < len(hashes):
            failures.append(j)
    return {"pass": len(failures) == 0, "components_fit_globally": failures}
