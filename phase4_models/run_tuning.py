"""
phase4_models/run_tuning.py — run the nested hyperparameter search.

Usage:
    python -m phase4_models.run_tuning              # all signal timeframes
    python -m phase4_models.run_tuning --tf D1 H4   # selected ones

Writes results_phase4/tuned_params.json, which run_phase4.py picks up
automatically on its next run.

The search sees ONLY the training segment (config backtest.splits.train).
The test and validation segments are never read here, so the numbers they
produce afterwards remain genuinely out-of-sample.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, load_parquet, save_json,
                          get_logger, load_signal_timeframes, VOL_WINDOW,
                          get_trial_count, seed_everything)
from common.splits import make_splits
from phase1_features.fracdiff import frac_diff_ffd
from phase3_baselines import l1_statistical as L1
from phase4_models.labeling import cusum_events
from phase4_models.tuning import tune

LOG = get_logger("phase4_tuning_run")


def main(only_tfs=None):
    cfg = load_config(); costs = load_costs()
    seed_everything(cfg["tuning"].get("seed", 0))
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase4"; outdir.mkdir(exist_ok=True)

    tfs = only_tfs or load_signal_timeframes(cfg)
    bt = cfg["backtest"]
    start_trials = get_trial_count()
    tuned, all_trials = {}, {}

    for tf in tfs:
        p = clean / f"XAUUSD_{tf}.parquet"
        fp = ROOT / "results_phase1" / f"features_{tf}.parquet"
        vp = ROOT / "results_phase3" / f"vol_forecasts_{tf}.parquet"
        if not (p.exists() and fp.exists() and vp.exists()):
            LOG.warning("[%s] missing phase1/phase3 outputs, skipping", tf)
            continue

        df = load_parquet(p)
        feats = load_parquet(fp)
        fc = load_parquet(vp)

        # TRAIN SEGMENT ONLY — test/validation are not touched here.
        segs = make_splits(df.index, bt["splits"], bt["embargo_bars"])
        train = next(s for s in segs if s.name == "train")
        df_tr = train.slice(df)
        LOG.info("[%s] tuning on TRAIN only: %s .. %s (%d bars of %d)",
                 tf, train.start.date(), train.end.date(), len(df_tr), len(df))

        w = VOL_WINDOW.get(tf, 12)
        sigma = (fc["har_forecast"] / np.sqrt(w)).reindex(df.index).ffill()
        side = np.sign(L1.vol_scaled_momentum(df)).reindex(df.index).fillna(0)
        fdp = frac_diff_ffd(np.log(df_tr["close"].clip(lower=1e-9)), 0.4)
        events = cusum_events(fdp, cfg["labeling"]["cusum_threshold_sigma"])
        events = events[events.isin(feats.dropna(how="all").index)]
        if len(events) < 150:
            LOG.warning("[%s] only %d training events, skipping", tf, len(events))
            continue

        cpt = ((costs["round_trip_cost_cents"].get("measured")
                or costs["round_trip_cost_cents"]["fallback"])
               * 0.01 / df_tr["close"].median())
        base_h = cfg["labeling"]["horizon_bars"].get(tf, 24)

        res = tune(tf, df_tr["close"], events, sigma.loc[train.start:train.end],
                   side.loc[train.start:train.end],
                   feats.loc[train.start:train.end],
                   base_h, cpt, cfg["cv"], cfg["tuning"])
        if res["best"]:
            b = res["best"]
            tuned[tf] = {"horizon_bars": int(b["h"]),
                         "horizon_mult": float(b["horizon_mult"]),
                         "k_upper": float(b["k_upper"]),
                         "k_lower": float(b["k_lower"]),
                         "gbm": {"max_depth": int(b["max_depth"]),
                                 "learning_rate": float(b["learning_rate"]),
                                 "min_child_samples": int(b["min_samples"])},
                         "inner_train_sharpe": float(b["sharpe_ann"]),
                         "inner_train_trades": int(b["n_trades"]),
                         "selected_on": "train segment, inner purged CV"}
        all_trials[tf] = res["trials"]

    save_json(tuned, ROOT / "results_phase4" / "tuned_params.json")
    save_json(all_trials, ROOT / "results_phase4" / "tuning_trials.json")
    spent = get_trial_count() - start_trials
    LOG.info("Tuning complete. %d trials spent (ledger %d -> %d). "
             "The DSR bar is now HIGHER by construction — that is the honest "
             "cost of searching.", spent, start_trials, get_trial_count())
    LOG.info("Wrote results_phase4/tuned_params.json — run_phase4 will use it.")
    return tuned


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="*", default=None)
    a = ap.parse_args()
    main(a.tf)
