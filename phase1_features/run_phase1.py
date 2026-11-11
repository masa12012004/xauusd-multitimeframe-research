"""
phase1_features/run_phase1.py — build features for each signal timeframe,
run the blocking leakage audit, select features, write outputs + gate.
"""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_parquet, save_parquet, save_json,
                          write_gate, get_logger, load_signal_timeframes)
from phase1_features.build_features import build_feature_matrix
from phase1_features.fracdiff import FracDiff
from phase1_features import leakage_audit as la
from phase1_features.selection import select_features

LOG = get_logger("phase1")


def _load_events():
    p = ROOT / "config" / "events.csv"
    try:
        ev = pd.read_csv(p, comment="#")
        ev["timestamp_utc"] = pd.to_datetime(ev["timestamp_utc"], utc=True)
        return ev[ev["tier"] == 1].set_index("timestamp_utc").sort_index()
    except Exception:
        return None


def main():
    cfg = load_config()
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase1"
    outdir.mkdir(exist_ok=True)
    sessions = cfg["sessions"]
    events = _load_events()

    # which TFs are signal-generating (from Phase 0 viability)
    signal_tfs = load_signal_timeframes(cfg)

    # preload HTF closes for projection
    closes = {}
    for tf in cfg["timeframes"]:
        p = clean / f"XAUUSD_{tf}.parquet"
        if p.exists():
            closes[tf] = load_parquet(p)["close"]

    ticks_path = clean / "XAUUSD_ticks.parquet"
    ticks = load_parquet(ticks_path) if ticks_path.exists() else None

    catalog, leak_report, stationarity = {}, {}, {}
    all_pass = True

    for tf in signal_tfs:
        p = clean / f"XAUUSD_{tf}.parquet"
        if not p.exists():
            continue
        df = load_parquet(p)
        LOG.info("[%s] building features on %d bars", tf, len(df))

        # fit fracdiff d on the first 70% (proxy for a training window)
        fd = FracDiff(cfg["fracdiff"]["d_grid"], cfg["fracdiff"]["threshold"],
                      cfg["fracdiff"]["adf_pvalue"])
        cut = df.index[int(len(df) * 0.7)]
        fd.fit(df["close"], cut)
        LOG.info("[%s] fracdiff d=%.2f", tf, fd.d_)

        build_fn = partial(build_feature_matrix, tf=tf, sessions=sessions,
                           events=events, htf_closes=closes, ticks=ticks,
                           frac_d=fd.d_)
        import time as _t
        _t0 = _t.time()
        feats = build_fn(df)
        LOG.info("[%s] built %d features in %.1fs; running leakage audit...",
                 tf, feats.shape[1], _t.time() - _t0)

        # forward-return sign target for audit + selection
        h = cfg["labeling"]["horizon_bars"].get(tf, 24)
        fwd = np.log(df["close"]).shift(-h) - np.log(df["close"])
        fwd = fwd.reindex(feats.index)

        cols = feats.columns.tolist()
        # ---- leakage audit (blocking) ----
        test_cols = [c for c in cols if not c.startswith("sess_")][:40]
        shift = la.shift_test(build_fn, df, test_cols)
        ppred = la.perfect_predictor_test(feats, cols, fwd,
                                          cfg["features"]["single_feature_auc_leak"],
                                          horizon=h)
        # shift test = definitive causal-leak test (BLOCKING).
        # perfect-predictor flags = quarantine those features (playbook §9A P1).
        quarantine = list(ppred["flagged"].keys())
        leak_report[tf] = {"shift": shift, "perfect_predictor": ppred,
                           "quarantined": quarantine}
        tf_leak_ok = shift["pass"]          # only true (shift) leaks block
        if shift["failing_cols"]:
            LOG.error("[%s] TRUE LEAK (shift): %s", tf, shift["failing_cols"])
        if quarantine:
            LOG.warning("[%s] quarantined (single-feat AUC>%.2f): %s", tf,
                        cfg["features"]["single_feature_auc_leak"], quarantine)

        # ---- selection (excluding quarantined features) ----
        LOG.info("[%s] audit done (%.1fs); selecting features...", tf, _t.time() - _t0)
        cand = feats.drop(columns=quarantine, errors="ignore")
        chosen, sel_info = select_features(
            cand, (fwd > 0).astype(int),
            cfg["features"]["max_corr"], cfg["features"]["target_max"])
        LOG.info("[%s] selected %d features (total %.1fs)", tf, len(chosen), _t.time() - _t0)
        feats_out = feats[chosen].copy()
        save_parquet(feats_out, outdir / f"features_{tf}.parquet")
        catalog[tf] = {"selected": chosen, "n_selected": len(chosen),
                       "fracdiff_d": fd.d_, "selection": sel_info,
                       "state_hash": fd.state_hash()}

        # ---- stationarity (ADF proxy) on selected ----
        from phase1_features.fracdiff import _adf_pvalue
        st = {c: round(_adf_pvalue(feats_out[c].dropna().values), 3)
              for c in chosen[:30]}
        stationarity[tf] = st

        n_ok = cfg["features"]["target_min"] <= len(chosen) <= cfg["features"]["target_max"] + 5
        all_pass = all_pass and tf_leak_ok

    save_json(catalog, outdir / "feature_catalog.json")
    save_json(leak_report, outdir / "leakage_report.json")
    save_json(stationarity, outdir / "stationarity_report.json")

    g = cfg["gates"]["phase1"]
    n_true_leaks = sum(0 if r["shift"]["pass"] else 1 for r in leak_report.values())
    n_quarantined = sum(len(r["quarantined"]) for r in leak_report.values())
    criteria = {
        "true_leak_failures": {"value": n_true_leaks, "threshold": g["max_leak_failures"],
                               "pass": n_true_leaks <= g["max_leak_failures"]},
        "timeframes_built": {"value": len(catalog), "threshold": 1,
                             "pass": len(catalog) >= 1},
        "quarantined_features": {"value": n_quarantined, "threshold": 999,
                                 "pass": True},  # informational
    }
    return write_gate(1, outdir, criteria, "PROCEED_TO_PHASE_2",
                      artifacts=[f"results_phase1/features_{tf}.parquet" for tf in catalog],
                      notes=f"Signal TFs featurized: {list(catalog)}")


if __name__ == "__main__":
    main()
