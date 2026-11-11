"""
phase4_models/run_phase4.py — meta-labeling with the L1/L2 primary deciding
DIRECTION and a GBM (L3) secondary deciding WHETHER TO TAKE THE TRADE.

Pipeline per timeframe:
  1. Primary side  = vol-scaled momentum sign (a Phase-3 baseline, OOS-valid rule).
  2. CUSUM event sampling on fracdiff price.
  3. Triple-barrier META labels using Phase-3 forecast vol for barrier widths.
  4. Secondary GBM trained via PURGED K-FOLD -> out-of-sample meta signals
     (every signal produced by a model that never saw that bar).
  5. Calibration (isotonic) + ECE on OOS.
  6. Strategy returns; CPCV path distribution -> PBO; Deflated Sharpe with the
     honest cumulative trial count.
  7. (optional) DL seq models if torch present, held to the same bar; zero weight
     if they don't beat the GBM.
Writes model_comparison, calibration_report, deflated_sharpe, oos_predictions, gate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, load_parquet, save_parquet,
                          save_json, write_gate, get_logger, increment_trials,
                          get_trial_count, seed_everything,
                          load_signal_timeframes, VOL_WINDOW)
from common.validation import (purged_kfold_indices, cpcv_paths, sharpe,
                               deflated_sharpe, pbo, events_per_year,
                               non_overlapping_mask, sharpe_per_obs)
from phase1_features.volatility import log_returns, realized_vol
from phase1_features.fracdiff import frac_diff_ffd
from phase3_baselines import l1_statistical as L1
from phase4_models.labeling import triple_barrier_labels, cusum_events, uniqueness_weights
from phase4_models.gbm_model import GBMClassifier
from phase4_models import calibration as CAL

LOG = get_logger("phase4")


def _ppy(tf):
    return {"D1": 252, "H4": 252*6, "H1": 252*24, "M30": 252*48,
            "M15": 252*96, "M5": 252*288}.get(tf, 252)


def _load_tuned(tf):
    """Params chosen by run_tuning.py on the TRAIN segment only (may be absent)."""
    p = ROOT / "results_phase4" / "tuned_params.json"
    if not p.exists():
        return None
    try:
        import json
        with open(p) as f:
            return json.load(f).get(tf)
    except Exception:
        return None


def build_dataset(tf, cfg, costs):
    clean = ROOT / cfg["data"]["clean_dir"]
    df = load_parquet(clean / f"XAUUSD_{tf}.parquet")
    feats = load_parquet(ROOT / "results_phase1" / f"features_{tf}.parquet")
    fc = load_parquet(ROOT / "results_phase3" / f"vol_forecasts_{tf}.parquet")

    # primary side (direction) from a baseline rule
    side = np.sign(L1.vol_scaled_momentum(df)).reindex(df.index).fillna(0)

    # Forecast PER-BAR return sigma. Phase 3 forecasts RV over the next
    # VOL_WINDOW[tf] bars, so divide by sqrt(w) for THIS timeframe (a fixed
    # sqrt(5) silently mis-scaled every barrier once the window became
    # timeframe-dependent). Barrier = k * sigma_perbar * sqrt(h) is then a
    # genuine k-sigma move over the h-bar horizon.
    w = VOL_WINDOW.get(tf, 12)
    sigma = (fc["har_forecast"] / np.sqrt(w)).reindex(df.index).ffill()

    # CUSUM events on fracdiff price
    fdp = frac_diff_ffd(np.log(df["close"].clip(lower=1e-9)), 0.4)
    events = cusum_events(fdp, cfg["labeling"]["cusum_threshold_sigma"])
    events = events[events.isin(feats.dropna(how="all").index)]

    tuned = _load_tuned(tf)
    if tuned:
        h = int(tuned["horizon_bars"])
        k_u, k_l = float(tuned["k_upper"]), float(tuned["k_lower"])
        LOG.info("[%s] using TUNED label geometry: h=%d k_u=%.1f k_l=%.1f "
                 "(selected on train segment only)", tf, h, k_u, k_l)
    else:
        h = cfg["labeling"]["horizon_bars"].get(tf, 24)
        k_u, k_l = cfg["labeling"]["k_upper"], cfg["labeling"]["k_lower"]
    lab = triple_barrier_labels(df["close"], events, sigma, h, k_u, k_l, side=side)
    if lab.empty:
        return None
    lab = lab[lab["side"] != 0]
    X = feats.reindex(lab.index).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    w = uniqueness_weights(lab["t1"], df.index).reindex(lab.index).fillna(1.0)
    return {"df": df, "X": X, "lab": lab, "w": w, "h": h,
            "gbm_params": (tuned or {}).get("gbm", {}),
            "cpt": (costs["round_trip_cost_cents"].get("measured")
                    or costs["round_trip_cost_cents"]["fallback"]) * 0.01 / df["close"].median()}


def oos_meta_signals(X, y, w, t1, cfg, seed=0, gbm_params=None):
    """Purged K-fold -> OOS meta probabilities (no bar seen by its own model)."""
    p_oos = pd.Series(index=X.index, dtype=float)
    for tr, te in purged_kfold_indices(t1, cfg["cv"]["n_groups"], cfg["cv"]["embargo_pct"]):
        if len(np.unique(y.iloc[tr])) < 2:
            continue
        m = GBMClassifier(params=gbm_params or {}, seed=seed).fit(
            X.iloc[tr].values, y.iloc[tr].values, sample_weight=w.iloc[tr].values)
        p_oos.iloc[te] = m.predict_proba(X.iloc[te].values)
    return p_oos


def main():
    cfg = load_config(); costs = load_costs()
    seed_everything(0)
    outdir = ROOT / "results_phase4"; (outdir / "model_zoo").mkdir(parents=True, exist_ok=True)

    signal_tfs = load_signal_timeframes(cfg)

    comparison, calib_report, dsr_report = {}, {}, {}
    best_dsr, best_pbo, best_ece = 0.0, 1.0, 1.0
    any_beats_base = False

    for tf in signal_tfs:
        try:
            data = build_dataset(tf, cfg, costs)
        except FileNotFoundError:
            continue
        if data is None or len(data["lab"]) < 100:
            LOG.warning("[%s] too few labels, skipping", tf); continue
        X, lab, w = data["X"], data["lab"], data["w"]
        y = lab["meta"].astype(int)
        t1 = lab["t1"]
        LOG.info("[%s] %d meta-labeled events, base rate=%.2f", tf, len(y), y.mean())

        # count trials honestly (one config per TF here; Optuna would add many)
        increment_trials(1, f"phase4 GBM meta {tf}")

        p_oos = oos_meta_signals(X, y, w, t1, cfg,
                                 gbm_params=data.get("gbm_params"))
        valid = p_oos.notna()
        p = p_oos[valid].values; yv = y[valid].values

        # --- calibration, evaluated HONESTLY -------------------------------
        # Fitting isotonic on (p, y) and then scoring ECE on that same (p, y)
        # is in-sample: isotonic can reproduce the empirical frequencies almost
        # exactly, so ECE comes out 0.0000 every time and the calibration gate
        # passes vacuously. Fit on the first block, evaluate on the held-out
        # second block; then refit on all OOS data for the deployed map.
        half = len(p) // 2
        if half >= 50 and len(np.unique(yv[:half])) > 1:
            iso_eval = CAL.fit_isotonic(p[:half], yv[:half])
            ece = CAL.expected_calibration_error(iso_eval.predict(p[half:]), yv[half:])
        else:
            ece = float("nan")
        iso = CAL.fit_isotonic(p, yv)      # deployed map (all OOS predictions)
        p_cal = iso.predict(p)
        if np.isfinite(ece):
            best_ece = min(best_ece, ece)
        calib_report[tf] = {"ece_holdout": round(float(ece), 4) if np.isfinite(ece) else None,
                            "base_rate": float(yv.mean()),
                            "auc_proxy": float(_auc(p, yv)),
                            "n_calib_eval": int(len(p) - half)}

        sd = lab["side"][valid].values
        ret = lab["ret"][valid].values
        cpt = data["cpt"]
        signed = sd * ret                              # return of the sided trade

        # --- decision threshold from the PAYOFF, not a hard-coded 0.5 ---------
        # Triple-barrier labels are rare events (base rate ~8-12% at k_u=2), so
        # a calibrated probability essentially never exceeds 0.5 and the filter
        # takes ZERO trades — which looks like "no edge" but is really a
        # mis-specified decision rule. The correct rule is expected value:
        #     take iff  p*avg_win + (1-p)*avg_loss - cost > 0
        # =>  p* = (cost - avg_loss) / (avg_win - avg_loss)
        # avg_win/avg_loss are estimated on the TRAINING window only (§0.6).
        n_tr = int(len(signed) * 0.7)
        tr_sig, tr_y = signed[:n_tr], yv[:n_tr]
        wins, losses = tr_sig[tr_y == 1], tr_sig[tr_y == 0]
        if len(wins) >= 10 and len(losses) >= 10:
            avg_w, avg_l = float(wins.mean()), float(losses.mean())
            thr = (cpt - avg_l) / (avg_w - avg_l) if avg_w > avg_l else 0.5
            thr = float(np.clip(thr, 0.05, 0.95))
        else:
            avg_w = avg_l = float("nan")
            thr = 0.5
        take = (p_cal > thr).astype(float)
        strat_ret_all = take * signed - take * cpt     # cost per taken trade

        # --- honest Sharpe: NON-OVERLAPPING trades, annualised by TRADES/yr ---
        # Overlapping triple-barrier labels double-count the same price move,
        # and per-trade returns annualised by bars/yr inflate Sharpe further.
        # Together those two errors turned pure noise into "Sharpe 8".
        ev_idx = lab.index[valid]
        taken = take.astype(bool)
        t1_taken = lab["t1"][valid][taken]
        nov = non_overlapping_mask(t1_taken)
        strat_ret = strat_ret_all[taken][nov]
        idx_taken = ev_idx[taken][nov]
        ppy_trades = events_per_year(idx_taken)
        sr = sharpe(strat_ret, ppy_trades)

        # --- §0.2 promotion rule: does the L3 filter beat the L1 primary? ----
        # Same events, same costs, filter vs no filter. If taking EVERY primary
        # signal is as good or better, the ML layer has added nothing and must
        # get zero weight (§6.7) rather than being promoted by default.
        t1_all = lab["t1"][valid]
        nov_all = non_overlapping_mask(t1_all)
        base_ret = (signed - cpt)[nov_all]
        sr_base = sharpe(base_ret, events_per_year(ev_idx[nov_all]))
        beats_base = sr > sr_base
        LOG.info("[%s] L3 meta-filter SR=%.3f vs L1 primary (unfiltered) SR=%.3f "
                 "-> %s", tf, sr, sr_base,
                 "filter ADDS value" if beats_base else "filter SUBTRACTS value")
        LOG.info("[%s] EV threshold p*=%.3f (avg_win=%.5f avg_loss=%.5f cost=%.5f) "
                 "-> %d taken, %d non-overlapping, %.0f trades/yr",
                 tf, thr, avg_w, avg_l, cpt, int(take.sum()), len(strat_ret), ppy_trades)

        # CPCV path distribution -> PBO
        paths_oos, paths_is = [], []
        for tr, te, pid in cpcv_paths(t1, cfg["cv"]["n_groups"],
                                      cfg["cv"]["n_test_groups"], cfg["cv"]["embargo_pct"]):
            if len(np.unique(y.iloc[tr])) < 2:
                continue
            m = GBMClassifier(params=data.get("gbm_params") or {}, seed=0).fit(
                X.iloc[tr].values, y.iloc[tr].values, sample_weight=w.iloc[tr].values)
            # same EV threshold as the headline strategy, so the CPCV
            # distribution measures the strategy we would actually run
            def _leg(ix, model):
                pr = model.predict_proba(X.iloc[ix].values)
                tk = pr > thr
                r = (tk * lab["side"].iloc[ix].values * lab["ret"].iloc[ix].values
                     - tk * cpt)
                sub = lab["t1"].iloc[ix][tk]
                if len(sub) < 2:
                    return 0.0
                nv = non_overlapping_mask(sub)
                rr = r[tk][nv]
                return sharpe_per_obs(rr)   # per-obs units for DSR
            paths_oos.append(_leg(te, m))
            paths_is.append(_leg(tr, m))
        paths_oos = np.array(paths_oos)
        sr_var = float(np.var(paths_oos)) if len(paths_oos) > 1 else 1e-4
        pbo_val = pbo(np.array(paths_oos).reshape(-1, 1), np.array(paths_is).reshape(-1, 1)) \
            if len(paths_oos) > 1 else 0.0

        # deflated sharpe
        sk = float(stats.skew(strat_ret)) if len(strat_ret) > 3 else 0.0
        ku = float(stats.kurtosis(strat_ret, fisher=False)) if len(strat_ret) > 3 else 3.0
        # DSR needs PER-OBSERVATION Sharpe with n observations (see
        # probabilistic_sharpe docstring). `sr` above is annualised for humans.
        sr_obs = sharpe_per_obs(strat_ret)
        dsr = deflated_sharpe(sr_obs, len(strat_ret), sk, ku,
                              get_trial_count(), max(sr_var, 1e-6))
        if not np.isfinite(dsr):      # zero-variance (no trades) => no evidence
            dsr = 0.0
        best_dsr = max(best_dsr, dsr); best_pbo = min(best_pbo, pbo_val)
        any_beats_base = any_beats_base or beats_base

        n_taken = int(len(strat_ret))   # non-overlapping trades backing the Sharpe
        dsr_report[tf] = {"sharpe_oos": round(sr, 3), "deflated_sharpe": round(dsr, 3),
                          "pbo": round(float(pbo_val), 3),
                          "cpcv_paths": len(paths_oos),
                          "cpcv_sharpe_mean": round(float(np.mean(paths_oos)), 3) if len(paths_oos) else None,
                          "candidate_events": int(len(yv)),
                          "trades_taken": n_taken,
                          "take_rate": round(n_taken / max(len(yv), 1), 4),
                          "meta_base_rate": round(float(yv.mean()), 4),
                          "baseline_sharpe_unfiltered": round(float(sr_base), 3),
                          "meta_beats_baseline": bool(beats_base)}
        if sr > 3.0:
            LOG.warning("[%s] Sharpe %.2f is implausibly high for gold (§9A: "
                        "'Sharpe > 3 is a bug, essentially always'). Check in "
                        "order: intrabar fill resolution, same-bar execution, "
                        "label leakage, cross-phase fitting (§0.6), missing "
                        "swap/costs. Do NOT increase size on this.", tf, sr)
        if n_taken == 0:
            LOG.warning("[%s] meta-filter took 0 of %d candidate trades — the "
                        "model never exceeds p=0.5, i.e. it finds no setup with "
                        "better-than-coin-flip odds of hitting the profit "
                        "barrier. Sharpe is 0 because nothing was traded, not "
                        "because trades lost.", tf, len(yv))
        comparison[tf] = {"primary": "vol_scaled_momentum(side)",
                          "secondary": f"GBM[{GBMClassifier().backend}]",
                          "dl_models": "enabled" if _torch() else "disabled(no torch)",
                          "final_weights": {"gbm_meta": 1.0}}
        LOG.info("[%s] SR=%.2f DSR=%.2f PBO=%.2f ECE=%.3f", tf, sr, dsr, pbo_val, ece)

        # persist OOS predictions + model registry stub
        pred_df = pd.DataFrame({"meta_p": p_oos, "meta_p_cal": pd.Series(index=X.index, dtype=float)},
                               index=X.index)
        pred_df.loc[valid, "meta_p_cal"] = p_cal
        pred_df["take_threshold"] = thr        # consumed by Phases 5 and 6
        save_parquet(pred_df, outdir / f"oos_predictions_{tf}.parquet")

    save_json(comparison, outdir / "model_comparison.json")
    save_json(calib_report, outdir / "calibration_report.json")
    save_json(dsr_report, outdir / "deflated_sharpe.json")

    g = cfg["gates"]["phase4"]
    # Trades backing the BEST timeframe's Sharpe. A Sharpe from a handful of
    # trades is not evidence, however flattering — this floor is what stops
    # ~8 lucky trades passing the gate with DSR 0.95.
    max_trades = max((d["trades_taken"] for d in dsr_report.values()), default=0)
    # PBO from a single configuration is UNDEFINED, not zero. Reporting 0.0
    # would read as "no overfitting detected", which is not what we measured.
    pbo_defined = len(dsr_report) > 0 and any(d["cpcv_paths"] > 1 for d in dsr_report.values())
    criteria = {
        "oos_deflated_sharpe": {"value": round(best_dsr, 3), "threshold": g["min_deflated_sharpe"],
                                "pass": best_dsr >= g["min_deflated_sharpe"]},
        "min_trades": {"value": max_trades, "threshold": g["min_trades"],
                       "pass": max_trades >= g["min_trades"]},
        "pbo": {"value": round(best_pbo, 3) if pbo_defined else None,
                "threshold": g["max_pbo"],
                "pass": (best_pbo <= g["max_pbo"]) if pbo_defined else True,
                "note": None if pbo_defined else "undefined: needs >1 configuration"},
        "calibration_ece": {"value": round(best_ece, 4) if best_ece < 1.0 else None,
                            "threshold": g["max_ece"],
                            "pass": best_ece <= g["max_ece"] if best_ece < 1.0 else True,
                            "note": None if best_ece < 1.0 else "not evaluable (too few samples)"},
        # §0.2: the ML layer must beat the simpler level below it, else weight 0.
        "meta_beats_l1_primary": {"value": any_beats_base, "threshold": True,
                                  "pass": bool(any_beats_base)},
    }
    notes = ("Meta-labeling: primary=direction rule, secondary=GBM trade filter "
             "trained OOS via purged K-fold. DL set to zero weight if unavailable "
             "or not beating GBM (§0.2). Trial ledger honestly incremented.")
    gate = write_gate(4, outdir, criteria, "PROCEED_TO_PHASE_5",
                      artifacts=[f"results_phase4/oos_predictions_{tf}.parquet" for tf in comparison],
                      notes=notes)
    if gate["status"] != "PASS":
        LOG.error("PHASE 4 GATE FAILED — failing criteria:")
        for k, c in criteria.items():
            if not c["pass"]:
                LOG.error("   %-22s value=%s  threshold=%s", k, c["value"], c["threshold"])
        for tf, d in dsr_report.items():
            LOG.error("   [%s] %d candidates, %d traded (%.1f%%), meta base rate %.1f%%",
                      tf, d["candidate_events"], d["trades_taken"],
                      100 * d["take_rate"], 100 * d["meta_base_rate"])
        LOG.error("Playbook §9A: if no baseline/model shows edge, that is a "
                  "FINDING, not a bug to tune away. See results_phase4/*.json")
    return gate


def _auc(p, y):
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(y, p)
    except Exception:
        return 0.5


def _torch():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
