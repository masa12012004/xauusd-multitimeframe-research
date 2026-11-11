"""
phase6_backtest/run_phase6.py — final event-driven backtest, walk-forward,
Monte Carlo, stress, and the tearsheet. Writes the Phase 6 gate (final
acceptance).
"""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, load_parquet, save_parquet,
                          save_json, write_gate, get_logger, get_trial_count,
                          load_signal_timeframes, VOL_WINDOW)
from common.splits import make_splits, split_report
from phase1_features.volatility import log_returns, realized_vol
from phase3_baselines import l1_statistical as L1
from phase6_backtest.engine import Backtester
from phase6_backtest import stats as ST
from phase6_backtest import stress as STR
from phase6_backtest.report import build_tearsheet

LOG = get_logger("phase6")


def _ppy(tf):
    return {"D1":252,"H4":252*6,"H1":252*24,"M30":252*48,"M15":252*96,"M5":252*288}.get(tf,252)


def _load_events():
    p = ROOT / "config" / "events.csv"
    try:
        ev = pd.read_csv(p, comment="#")
        ev["timestamp_utc"] = pd.to_datetime(ev["timestamp_utc"], utc=True)
        return pd.DatetimeIndex(ev[ev["tier"] == 1]["timestamp_utc"]).sort_values()
    except Exception:
        return None


def build_signal(df, tf, cfg):
    """Per-bar desired side: momentum direction gated by the Phase 4 meta filter."""
    side = np.sign(L1.vol_scaled_momentum(df)).reindex(df.index).fillna(0)
    predp = ROOT / "results_phase4" / f"oos_predictions_{tf}.parquet"
    if predp.exists():
        pr = load_parquet(predp)
        # use the EV-derived threshold from Phase 4, not a hard-coded 0.5 —
        # triple-barrier probabilities are rare-event scaled, so 0.5 takes
        # essentially no trades and the backtest measures nothing.
        thr = float(pr["take_threshold"].dropna().iloc[0]) if "take_threshold" in pr else 0.5
        take = (pr["meta_p_cal"].reindex(df.index).fillna(0) > thr).astype(float)
    else:
        take = pd.Series(1.0, index=df.index)
    return (side * take).fillna(0)


def main():
    cfg = load_config(); costs = load_costs()
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase6"; outdir.mkdir(exist_ok=True)
    events = _load_events()

    signal_tfs = load_signal_timeframes(cfg)
    exec_tfs = [tf for tf in signal_tfs if cfg["timeframes"][tf]["role"] in ("execution","structure")] or ["H1"]
    tf = exec_tfs[0]
    LOG.info("Backtesting execution timeframe: %s", tf)

    df = load_parquet(clean / f"XAUUSD_{tf}.parquet")
    fc = load_parquet(ROOT / "results_phase3" / f"vol_forecasts_{tf}.parquet")
    w = VOL_WINDOW.get(tf, 12)   # per-bar sigma from the w-bar RV forecast
    sigma = (fc["har_forecast"] / np.sqrt(w)).reindex(df.index).ffill()
    # Use the SAME label geometry Phase 4 selected, otherwise the backtest
    # measures a different strategy from the one that was chosen.
    from phase4_models.run_phase4 import _load_tuned
    tuned = _load_tuned(tf)
    if tuned:
        h = int(tuned["horizon_bars"])
        k_u, k_l = float(tuned["k_upper"]), float(tuned["k_lower"])
        LOG.info("Using tuned geometry from Phase 4: h=%d k_u=%.1f k_l=%.1f", h, k_u, k_l)
    else:
        h = cfg["labeling"]["horizon_bars"].get(tf, 24)
        k_u, k_l = cfg["labeling"]["k_upper"], cfg["labeling"]["k_lower"]

    def bt_factory(d):
        s = sigma.reindex(d.index).ffill()
        return Backtester(d, costs, k_u, k_l, h, s, events,
                          cfg["risk"]["event_blackout_minutes"])

    signal = build_signal(df, tf, cfg)
    bt = bt_factory(df)
    trades, equity = bt.run(signal)
    ppy = _ppy(tf)

    # ---- chronological TRAIN / TEST / VALIDATION backtest ------------------
    # Each segment is run INDEPENDENTLY from the same starting capital, so the
    # three numbers are directly comparable and a strong train period cannot
    # flatter the later ones through compounding. Validation is the untouched
    # holdout and is the number that decides deployment.
    bt_cfg = cfg["backtest"]
    cap0 = float(bt_cfg["initial_capital"])
    segs = make_splits(df.index, bt_cfg["splits"], bt_cfg["embargo_bars"])
    split_results, split_equities = {}, {}
    for seg in segs:
        sub = seg.slice(df)
        if len(sub) < 50:
            split_results[seg.name] = {"note": "segment too short", **seg.to_dict()}
            continue
        s_tr, s_eq = bt_factory(sub).run(build_signal(sub, tf, cfg))
        eq_dollars = s_eq * cap0                    # every split starts at cap0
        split_equities[seg.name] = eq_dollars
        m = ST.performance_metrics(s_eq, s_tr, ppy, n_trials=max(get_trial_count(), 1))
        wk = ST.weekly_analysis(s_eq)
        m.update({
            "initial_capital": cap0,
            "final_capital": round(float(eq_dollars.iloc[-1]), 2),
            "pnl_dollars": round(float(eq_dollars.iloc[-1] - cap0), 2),
            "return_pct": round(float(s_eq.iloc[-1] - 1.0) * 100, 2),
            "n_trades": int(len(s_tr)),
            "window": seg.to_dict(),
            "weekly": wk,
        })
        split_results[seg.name] = m
        LOG.info("[%s] %-10s %s..%s | $%.0f -> $%.0f (%+.2f%%) | trades=%d "
                 "Sharpe=%+.2f MaxDD=%.1f%%", tf, seg.name,
                 seg.start.date(), seg.end.date(), cap0,
                 eq_dollars.iloc[-1], m["return_pct"], len(s_tr),
                 m.get("sharpe", 0.0), 100 * m.get("max_dd", 0.0))
        if len(s_tr):
            s_tr.to_csv(outdir / f"trades_{seg.name}.csv", index=False)
        save_parquet(eq_dollars.to_frame("equity_usd"),
                     outdir / f"equity_{seg.name}.parquet")

    save_json({"splits": split_report(segs), "results": split_results},
              outdir / "split_performance.json")

    save_parquet((equity * cap0).to_frame("equity_usd"), outdir / "equity_curve.parquet")
    if len(trades):
        trades.to_csv(outdir / "trades.csv", index=False)

    metrics = ST.performance_metrics(equity, trades, ppy, n_trials=max(get_trial_count(), 1))
    metrics["initial_capital"] = cap0
    metrics["final_capital"] = round(float(equity.iloc[-1] * cap0), 2)
    weekly = ST.weekly_analysis(equity)
    mc = ST.monte_carlo_maxdd(trades["net"].values, n_boot=3000) if len(trades) else {}
    brk = ST.breakdown(trades)

    # weekly pnl csv
    wk = np.log(equity).diff().fillna(0).resample("W").sum()
    wk.to_frame("weekly_logret").to_csv(outdir / "weekly_pnl.csv")

    # ---- walk-forward (anchored, retrain proxy) ----
    from common.validation import anchored_walkforward, sharpe
    wf = []
    for fold in anchored_walkforward(df.index, n_folds=6):
        sub = df.loc[fold.test_start:fold.test_end]
        if len(sub) < 50:
            continue
        tr, eq = bt_factory(sub).run(build_signal(sub, tf, cfg))
        r = np.log(eq).diff().dropna().values
        wf.append({"start": str(fold.test_start.date()), "end": str(fold.test_end.date()),
                   "sharpe": round(sharpe(r, ppy), 3), "return": round(float(eq.iloc[-1]-1), 4),
                   "n_trades": int(len(tr))})
    pos_windows = sum(1 for w in wf if w["return"] > 0)

    # ---- stress ----
    stress_res = {}
    for name, (a, b) in STR.HISTORICAL_WINDOWS.items():
        try:
            stress_res[name] = STR.run_window(bt_factory, lambda d: build_signal(d, tf, cfg), df, a, b)
        except Exception as e:
            stress_res[name] = {"error": str(e)}

    report = {"timeframe": tf, "metrics": metrics, "weekly": weekly,
              "monte_carlo": mc, "walk_forward": wf, "breakdown": brk,
              "positive_wf_windows": pos_windows, "n_wf_windows": len(wf),
              "initial_capital": cap0, "splits": split_report(segs),
              "split_results": split_results}
    save_json(report, outdir / "performance_report.json")
    save_json(stress_res, outdir / "stress_results.json")
    build_tearsheet(metrics, weekly, mc, brk, equity, outdir / "tearsheet.html")

    # ---- final acceptance gate ----
    if metrics.get("sharpe", 0) > 3.0:
        LOG.warning("Backtest Sharpe %.2f — §9A says a Sharpe above 3 on gold is "
                    "essentially always a bug. Check intrabar fill resolution, "
                    "same-bar execution, label leakage, cross-phase fitting, "
                    "survivorship in the event calendar, and missing swap.",
                    metrics["sharpe"])

    g = cfg["gates"]["phase6"]
    # Judge on the VALIDATION segment — the only window never used for fitting
    # or selection. Falling back to full-sample metrics would grade the system
    # partly on data its parameters were chosen from.
    val = split_results.get("validation", {})
    graded_on = "validation" if val.get("n_trades") else "full_sample"
    src = val if graded_on == "validation" else metrics
    dsr = src.get("deflated_sharpe", 0.0)
    mdd_p95 = mc.get("maxdd_p95", src.get("max_dd", 1.0)) if mc else src.get("max_dd", 1.0)
    calmar = src.get("calmar", 0.0)
    cost_pct = src.get("cost_pct_of_gross", 1.0)
    wf_pos_frac = pos_windows / len(wf) if wf else 0.0
    n_tr = int(src.get("n_trades", 0) or 0)
    LOG.info("Gate graded on the %s segment.", graded_on)
    if graded_on == "full_sample":
        LOG.warning("Validation segment produced no trades — grading fell back "
                    "to full-sample metrics, which INCLUDE the training window. "
                    "Treat the result as optimistic.")
    criteria = {
        "deflated_sharpe": {"value": round(dsr, 3), "threshold": g["min_deflated_sharpe"],
                            "pass": dsr >= g["min_deflated_sharpe"]},
        "min_trades": {"value": n_tr, "threshold": g["min_trades"],
                       "pass": n_tr >= g["min_trades"]},
        "maxdd_p95": {"value": round(mdd_p95, 4), "threshold": g["max_dd_p95"],
                      "pass": mdd_p95 <= g["max_dd_p95"]},
        "calmar": {"value": round(calmar, 3), "threshold": g["min_calmar"],
                   "pass": calmar >= g["min_calmar"]},
        "cost_pct": {"value": round(cost_pct, 3), "threshold": g["max_cost_pct"],
                     "pass": cost_pct <= g["max_cost_pct"]},
        "positive_wf_windows": {"value": round(wf_pos_frac, 2), "threshold": 0.70,
                                "pass": wf_pos_frac >= 0.70},
    }
    notes = (f"Graded on the {graded_on} segment. Each split backtested "
             f"independently from ${cap0:,.0f}. Sharpe>3 => a bug (check intrabar "
             "fill, same-bar exec, label leakage, cross-phase fitting, swap). "
             "MaxDD to plan for is the 95th-pct MC value.")
    return write_gate(6, outdir, criteria, "DEPLOY_PAPER_TRADE",
                      artifacts=["results_phase6/tearsheet.html", "results_phase6/trades.csv"],
                      notes=notes)


if __name__ == "__main__":
    main()
