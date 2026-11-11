"""
phase4_models/tuning.py — nested hyperparameter search (§6.3).

DESIGN, and why it is shaped this way
-------------------------------------
The search runs INSIDE the training window only. The test and validation
segments are never touched during selection, so the number they produce
afterwards is a genuine out-of-sample result rather than the best of N
in-sample fits.

EVERY trial increments the global trial ledger. That directly raises the
Deflated Sharpe bar (the deflated benchmark grows with the number of
configurations tried), which is the honest accounting price of searching.
It is also why the default budget is deliberately small: searching 500
configurations does not find a better strategy, it finds a luckier one, and
DSR is designed to see through exactly that.

WHAT is searched, and why label geometry comes first
----------------------------------------------------
Diagnostics on real XAUUSD showed the same momentum signal scoring ~1.00
Sharpe held continuously but ~0.26 once chopped into triple-barrier trades.
The edge was being destroyed by the LABEL, before any model saw the data.
So the search space is led by `horizon_mult`, `k_upper`, `k_lower` — the trade
construction — with GBM knobs secondary. Tuning tree depth cannot rescue a
label whose horizon does not match the signal's natural holding period.

Selection metric is the inner purged-CV Sharpe of the *net* strategy (costs
included), not classifier AUC: a model can rank trades well and still lose
money after costs, which is precisely what was observed.
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import get_logger, increment_trials
from common.validation import (purged_kfold_indices, sharpe_per_obs,
                               non_overlapping_mask, events_per_year, sharpe)
from phase4_models.gbm_model import GBMClassifier
from phase4_models.labeling import triple_barrier_labels, uniqueness_weights

LOG = get_logger("phase4_tuning")


def sample_space(space: dict, n_trials: int, seed: int = 0) -> list[dict]:
    """Random search over the configured grid, de-duplicated.

    Random beats exhaustive grid here: the grid is 5*4*3*3*4*3 = 2160 points,
    and evaluating all of them would both take forever and inflate the trial
    ledger to the point where no result could clear the deflated bar."""
    rng = np.random.default_rng(seed)
    keys = list(space)
    seen, out = set(), []
    for _ in range(n_trials * 20):
        if len(out) >= n_trials:
            break
        cand = {k: space[k][rng.integers(len(space[k]))] for k in keys}
        sig = tuple(sorted(cand.items()))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(cand)
    return out


def evaluate_config(cfg_trial: dict, close: pd.Series, events: pd.DatetimeIndex,
                    sigma: pd.Series, side: pd.Series, feats: pd.DataFrame,
                    base_h: int, cpt: float, cv_cfg: dict,
                    seed: int = 0, inner_folds: int = 4,
                    max_events: int = 6000) -> dict:
    """Score ONE configuration by inner purged CV on the training window.

    Returns the net, cost-adjusted, non-overlapping Sharpe — the same quantity
    the outer evaluation uses, so selection and reporting are commensurate."""
    h = max(2, int(round(base_h * cfg_trial["horizon_mult"])))
    lab = triple_barrier_labels(close, events, sigma, h,
                                cfg_trial["k_upper"], cfg_trial["k_lower"],
                                side=side)
    if lab.empty or len(lab) < 120:
        return {"score": -np.inf, "reason": "too few labels", "h": h}
    lab = lab[lab["side"] != 0]
    if len(lab) > max_events:            # even stride keeps time ordering
        lab = lab.iloc[::int(np.ceil(len(lab) / max_events))]
    y = lab["meta"].astype(int)
    if y.nunique() < 2 or len(lab) < 120:
        return {"score": -np.inf, "reason": "degenerate labels", "h": h}

    X = feats.reindex(lab.index).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    w = uniqueness_weights(lab["t1"], close.index).reindex(lab.index).fillna(1.0)
    signed = (lab["side"] * lab["ret"]).values

    gbm_params = {"max_depth": int(cfg_trial["max_depth"]),
                  "learning_rate": float(cfg_trial["learning_rate"]),
                  "min_child_samples": int(cfg_trial["min_samples"])}

    p_oos = pd.Series(index=X.index, dtype=float)
    for tr, te in purged_kfold_indices(lab["t1"], inner_folds,
                                       cv_cfg["embargo_pct"]):
        if len(np.unique(y.iloc[tr])) < 2:
            continue
        m = GBMClassifier(params=gbm_params, seed=seed).fit(
            X.iloc[tr].values, y.iloc[tr].values, sample_weight=w.iloc[tr].values)
        p_oos.iloc[te] = m.predict_proba(X.iloc[te].values)

    valid = p_oos.notna().values
    if valid.sum() < 100:
        return {"score": -np.inf, "reason": "insufficient CV coverage", "h": h}

    pv, sv, yv = p_oos.values[valid], signed[valid], y.values[valid]
    # EV-derived threshold, estimated on the first 70% of THIS window only
    ntr = int(len(sv) * 0.7)
    wins, losses = sv[:ntr][yv[:ntr] == 1], sv[:ntr][yv[:ntr] == 0]
    if len(wins) >= 10 and len(losses) >= 10:
        aw, al = wins.mean(), losses.mean()
        thr = float(np.clip((cpt - al) / (aw - al), 0.05, 0.95)) if aw > al else 0.5
    else:
        thr = 0.5

    take = pv > thr
    if take.sum() < 30:
        return {"score": -np.inf, "reason": f"only {int(take.sum())} trades", "h": h}
    t1_taken = lab["t1"][valid][take]
    nov = non_overlapping_mask(t1_taken)
    r = (sv[take] - cpt)[nov]
    if len(r) < 20:
        return {"score": -np.inf, "reason": "too few non-overlapping", "h": h}
    idx = lab.index[valid][take][nov]
    return {"score": float(sharpe_per_obs(r)),
            "sharpe_ann": float(sharpe(r, events_per_year(idx))),
            "n_trades": int(len(r)), "threshold": thr, "h": h,
            "n_labels": int(len(lab)), "base_rate": float(y.mean())}


def tune(tf: str, close, events, sigma, side, feats, base_h, cpt,
         cv_cfg, tune_cfg) -> dict:
    """Random search on the TRAINING window. Returns the best config plus the
    full trial table (kept so the search budget is auditable)."""
    trials = sample_space(tune_cfg["space"], tune_cfg["n_trials"], tune_cfg["seed"])
    LOG.info("[%s] tuning: %d configurations (each one increments the trial "
             "ledger and raises the DSR bar)", tf, len(trials))
    results = []
    best = None
    for i, t in enumerate(trials):
        res = evaluate_config(t, close, events, sigma, side, feats,
                              base_h, cpt, cv_cfg,
                              inner_folds=tune_cfg.get("inner_folds", 4),
                              max_events=tune_cfg.get("max_events", 6000))
        increment_trials(1, f"phase4 tuning {tf} trial{i}")
        rec = {**t, **res}
        results.append(rec)
        if np.isfinite(res["score"]) and (best is None or res["score"] > best["score"]):
            best = rec
        if (i + 1) % 6 == 0 or i == len(trials) - 1:
            b = f"{best['sharpe_ann']:+.2f}" if best else "none"
            LOG.info("[%s]   %d/%d evaluated, best inner Sharpe %s",
                     tf, i + 1, len(trials), b)
    if best is None:
        LOG.warning("[%s] no configuration produced a usable strategy", tf)
        return {"best": None, "trials": results}
    LOG.info("[%s] BEST: h=%d (x%.1f) k_u=%.1f k_l=%.1f depth=%d lr=%.3f "
             "-> inner Sharpe %+.2f on %d trades", tf, best["h"],
             best["horizon_mult"], best["k_upper"], best["k_lower"],
             best["max_depth"], best["learning_rate"],
             best["sharpe_ann"], best["n_trades"])
    return {"best": best, "trials": results}
