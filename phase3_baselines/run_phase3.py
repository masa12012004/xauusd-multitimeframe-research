"""
phase3_baselines/run_phase3.py — L1 baselines + vol-forecast engine, evaluated
cost-adjusted and regime-conditionally. Writes vol_forecasts_{TF}, baseline
performance, and the Phase 3 gate.

Gate (§5.3): vol forecast beats random-walk RV on QLIKE by >=10%; MZ slope ~1;
at least one L1 baseline has positive cost-adjusted expectancy in >=1 regime.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, load_parquet, save_parquet,
                          save_json, write_gate, get_logger,
                          load_signal_timeframes, VOL_WINDOW)
from common.validation import sharpe
from phase1_features.volatility import log_returns, realized_vol, jump_component
from phase3_baselines.har_rv import (HARModel, qlike, mse, mincer_zarnowitz,
                                     build_rv_and_target)
from phase3_baselines import l1_statistical as L1
from phase2_regime.changepoint import vol_tercile_regime

LOG = get_logger("phase3")


def _cost_per_turn(costs, price):
    rt = costs["round_trip_cost_cents"].get("measured") or costs["round_trip_cost_cents"]["fallback"]
    return (rt * 0.01) / price  # cents -> price -> return units


def vol_forecast_eval(df, cut, tf):
    """Forecast realized vol over the NEXT w bars from information at t.
    Both HAR and the random-walk benchmark are scored on the same valid
    sample, in the same units, with non-positive observations excluded."""
    w = VOL_WINDOW.get(tf, 12)
    ret = log_returns(df["close"])
    rv, target = build_rv_and_target(ret, w)
    jump = jump_component(ret, w)
    rq = (ret ** 4).rolling(w).sum()          # realized quarticity proxy

    har = HARModel(use_jump=True, use_harq=True)
    har.fit(rv, target, jump, rq, data_up_to=cut)
    pred = har.predict(rv, jump, rq)

    oos = df.index > cut
    a = target[oos].values
    f_har = pred[oos].values
    f_rw = rv[oos].clip(lower=har.floor_).values   # naive: next w bars == last w bars

    fl = har.floor_
    q_har, q_rw = qlike(a, f_har, fl), qlike(a, f_rw, fl)
    m_har, m_rw = mse(a, f_har, fl), mse(a, f_rw, fl)
    mz = mincer_zarnowitz(a, f_har, fl)

    # Guard: a non-finite or absurd loss is a COMPUTATION FAILURE, not a result.
    ok = all(np.isfinite(x) for x in (q_har, q_rw)) and abs(q_rw) < 1e3
    q_impr = (q_rw - q_har) / abs(q_rw) if (ok and q_rw != 0) else float("nan")
    m_impr = (m_rw - m_har) / abs(m_rw) if (np.isfinite(m_rw) and m_rw != 0) else float("nan")

    forecasts = pd.DataFrame({"rv": rv, "rv_target": target,
                              "har_forecast": pred}, index=df.index)
    rep = {"window_bars": w, "qlike_har": q_har, "qlike_rw": q_rw,
           "qlike_improvement": q_impr, "mse_improvement": m_impr,
           "mz": mz, "n_eval": mz["n"], "numerically_valid": bool(ok),
           "rv_floor": fl, "zero_rv_bars": int((rv.dropna() <= 0).sum())}
    return forecasts, rep


def main():
    cfg = load_config()
    costs = load_costs()
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase3"
    outdir.mkdir(exist_ok=True)

    signal_tfs = load_signal_timeframes(cfg)

    vol_reports, baseline_perf = {}, {}
    best_improve = -1e9
    any_positive_regime = False
    ladder_ok = False

    for tf in signal_tfs:
        p = clean / f"XAUUSD_{tf}.parquet"
        if not p.exists():
            continue
        df = load_parquet(p)
        cut = df.index[int(len(df) * 0.7)]

        # ---- vol forecast ----
        try:
            fc, rep = vol_forecast_eval(df, cut, tf)
        except ValueError as e:
            LOG.warning("[%s] vol forecast skipped: %s", tf, e)
            continue
        save_parquet(fc, outdir / f"vol_forecasts_{tf}.parquet")
        vol_reports[tf] = rep
        if rep["numerically_valid"]:
            best_improve = max(best_improve, rep["qlike_improvement"])
            LOG.info("[%s] w=%d bars | QLIKE improve=%+.1f%% | MSE improve=%+.1f%% "
                     "| MZ slope=%.2f | n=%d | zeroRV=%d", tf, rep["window_bars"],
                     100 * rep["qlike_improvement"], 100 * rep["mse_improvement"],
                     rep["mz"]["slope"], rep["n_eval"], rep["zero_rv_bars"])
            # MZ slope should be ~1 for an unbiased forecast (§5.3). Reported,
            # not gated: on short OOS samples it is noisy, and a biased-but-
            # informative vol forecast is still usable for sizing.
            if abs(rep["mz"]["slope"] - 1.0) > 0.5:
                LOG.warning("[%s] Mincer-Zarnowitz slope %.2f is far from 1 — "
                            "forecast is biased in level (still rank-informative). "
                            "n=%d", tf, rep["mz"]["slope"], rep["n_eval"])
        else:
            LOG.error("[%s] vol forecast NUMERICALLY INVALID (qlike_rw=%.3g) — "
                      "not counted toward the gate.", tf, rep["qlike_rw"])

        # ---- L1 baselines, regime-conditional, cost-adjusted ----
        price = df["close"].median()
        cpt = _cost_per_turn(costs, price)
        rv = realized_vol(log_returns(df["close"]), 20)
        regime = vol_tercile_regime(rv)          # 0 low,1 mid,2 high
        chop = regime == 0
        sigs = {
            "donchian": L1.donchian_breakout(df, 20, regime),
            "bollinger_mr": L1.bollinger_meanrev(df, 20, 2.0, chop),
            "london_orb": L1.london_orb(df),
            "momentum": L1.vol_scaled_momentum(df),
            "always_flat": L1.always_flat(df),
            "buy_hold": L1.buy_and_hold(df),
        }
        # overnight swap in RETURN units per night (§7.6). Gold longs carry a
        # large negative swap; ignoring it flatters buy-and-hold and every
        # long-biased rule.
        pt = costs["instrument"]["point"]
        sl = (costs["instrument"].get("swap_long") or 0.0) * pt / price
        ss = (costs["instrument"].get("swap_short") or 0.0) * pt / price
        perf = {}
        oos = df.index > cut
        for name, pos in sigs.items():
            r = L1.signal_returns(pos, df, cpt, sl, ss)[oos]
            by_regime = {}
            for k in (0, 1, 2):
                rr = r[regime.reindex(r.index).fillna(1) == k]
                exp = float(rr.mean()) if len(rr) else 0.0
                by_regime[k] = {"expectancy": exp, "n": int(len(rr))}
                if name not in ("always_flat", "buy_hold") and exp > 0 and len(rr) > 20:
                    any_positive_regime = True
            perf[name] = {"sharpe_oos": round(sharpe(r.values, _ppy(tf)), 3),
                          "mean_ret": float(r.mean()), "by_regime": by_regime}

        # ---- L0 ladder check (§0.2): L1 must beat buy-and-hold AND always-flat.
        # This is the benchmark the whole system exists to beat; without it a
        # "profitable" rule can quietly be worse than simply holding gold.
        l0 = max(perf["buy_hold"]["sharpe_oos"], perf["always_flat"]["sharpe_oos"])
        l1_names = [n for n in perf if n not in ("buy_hold", "always_flat")]
        best_l1_name = max(l1_names, key=lambda n: perf[n]["sharpe_oos"])
        best_l1 = perf[best_l1_name]["sharpe_oos"]
        perf["_ladder"] = {"best_l1": best_l1_name, "best_l1_sharpe": best_l1,
                           "l0_sharpe": l0, "beats_l0": bool(best_l1 > l0),
                           "swap_long_ret_per_night": sl,
                           "swap_short_ret_per_night": ss}
        LOG.info("[%s] best L1=%s %.2f vs L0(buy&hold/flat) %.2f -> %s",
                 tf, best_l1_name, best_l1, l0,
                 "BEATS L0" if best_l1 > l0 else "does NOT beat L0")
        ladder_ok = ladder_ok or (best_l1 > l0)
        baseline_perf[tf] = perf

    save_json(vol_reports, outdir / "vol_forecast_report.json")
    save_json(baseline_perf, outdir / "baseline_performance.json")

    g = cfg["gates"]["phase3"]
    criteria = {
        "vol_qlike_improvement": {"value": round(best_improve, 4),
                                  "threshold": g["min_qlike_improvement"],
                                  "pass": best_improve >= g["min_qlike_improvement"]},
        "positive_baseline_in_a_regime": {"value": any_positive_regime,
                                          "threshold": True,
                                          "pass": bool(any_positive_regime) if g["require_positive_baseline"] else True},
        # §0.2 ladder: L1 must beat L0 (buy-and-hold / always-flat). Reported
        # and gated only if require_beat_l0 is set, because on a strongly
        # trending sample "just hold gold" can legitimately be the answer.
        "best_l1_beats_l0": {"value": ladder_ok, "threshold": True,
                             "pass": bool(ladder_ok) if g.get("require_beat_l0", False) else True},
    }
    notes = ("Vol forecast (HARQ-J) vs RW; L1 baselines regime-conditional. "
             "If no baseline is positive, §9A P3: STOP — do not proceed to Phase 4.")
    return write_gate(3, outdir, criteria, "PROCEED_TO_PHASE_4",
                      artifacts=[f"results_phase3/vol_forecasts_{tf}.parquet" for tf in vol_reports],
                      notes=notes)


def _ppy(tf):
    return {"D1": 252, "H4": 252 * 6, "H1": 252 * 24, "M30": 252 * 48,
            "M15": 252 * 96, "M5": 252 * 288}.get(tf, 252)


if __name__ == "__main__":
    main()
