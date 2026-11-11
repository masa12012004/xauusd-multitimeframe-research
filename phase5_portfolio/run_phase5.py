"""
phase5_portfolio/run_phase5.py — fuse signals across timeframes, size positions
through the layered stack, and produce target_positions + risk_report + gate.

Consumes: Phase 4 OOS calibrated meta probs, Phase 2 regime labels/confidence,
Phase 3 vol forecasts. Emits a single netted target-exposure series per
execution timeframe (the 7 TFs are one gold position, one risk budget).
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
                          load_signal_timeframes)
from common.validation import max_drawdown
from phase1_features.volatility import log_returns, realized_vol
from phase3_baselines import l1_statistical as L1
from phase5_portfolio.signal_fusion import fuse
from phase5_portfolio import position_sizing as SZ
from phase5_portfolio.risk_engine import cvar, evt_pot_tail, running_drawdown, dd_governor_multiplier

LOG = get_logger("phase5")


def _htf_bias(df_htf):
    ema_f = df_htf["close"].ewm(span=10).mean()
    ema_s = df_htf["close"].ewm(span=50).mean()
    return np.sign(ema_f - ema_s).shift(1)


def main():
    cfg = load_config(); costs = load_costs()
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase5"; outdir.mkdir(exist_ok=True)
    risk = cfg["risk"]

    signal_tfs = load_signal_timeframes(cfg)
    exec_tfs = [tf for tf in signal_tfs if cfg["timeframes"][tf]["role"] in ("execution", "structure")]
    if not exec_tfs:
        exec_tfs = [tf for tf in signal_tfs if tf in ("H1", "M30", "M15")]

    # regime confidence (from D1/H4 Phase 2), projected to exec index later
    reg_conf = {}
    for tf in ("H4", "D1"):
        p = ROOT / "results_phase2" / f"regime_labels_{tf}.parquet"
        if p.exists():
            reg_conf[tf] = load_parquet(p)["regime_confidence"]

    risk_report, sizing_diag = {}, {}
    all_ok = True
    targets = {}

    for tf in exec_tfs:
        df = load_parquet(clean / f"XAUUSD_{tf}.parquet")
        predp = ROOT / "results_phase4" / f"oos_predictions_{tf}.parquet"
        if not predp.exists():
            LOG.warning("[%s] no Phase 4 predictions, skipping", tf); continue
        pred = load_parquet(predp)
        take_prob = pred["meta_p_cal"].fillna(0)
        take_thr = (float(pred["take_threshold"].dropna().iloc[0])
                    if "take_threshold" in pred else 0.5)

        side = np.sign(L1.vol_scaled_momentum(df)).reindex(df.index).fillna(0)
        # HTF bias from H4 (fallback D1)
        htf_src = "H4" if (clean / "XAUUSD_H4.parquet").exists() else "D1"
        htf_bias = _htf_bias(load_parquet(clean / f"XAUUSD_{htf_src}.parquet"))
        htf_bias = htf_bias.reindex(df.index, method="ffill")

        rc = reg_conf.get("H4", reg_conf.get("D1"))
        rc = rc.reindex(df.index, method="ffill") if rc is not None else pd.Series(0.6, index=df.index)
        unc = pd.Series(0.2, index=df.index)  # placeholder epistemic unc (deep-ensemble feeds this live)

        signal = fuse(side, take_prob, htf_bias, rc, unc, take_thr)

        # ---- sizing: vol targeting + regime + DD governor (applied path-wise) ----
        ret = log_returns(df["close"])
        ann = np.sqrt({"D1":252,"H4":252*6,"H1":252*24,"M30":252*48,"M15":252*96,"M5":252*288}.get(tf,252))
        sigma_ann = (realized_vol(ret, 20) / np.sqrt(20) * ann).reindex(signal.index)
        vt = (risk["vol_target_annual"] / sigma_ann.replace(0, np.nan)).clip(0, 3).fillna(0)
        base_pos = (signal * vt).clip(-1, 1)

        # path-dependent DD governor
        equity = [1.0]; governed = []
        r_al = ret.reindex(base_pos.index).fillna(0).values
        bp = base_pos.values
        peak = 1.0
        for i in range(len(bp)):
            dd = (peak - equity[-1]) / peak
            mult = dd_governor_multiplier(dd, risk["dd_governor"])
            pos = bp[i] * mult
            governed.append(pos)
            eq = equity[-1] * (1 + pos * r_al[i])
            equity.append(eq); peak = max(peak, eq)
        governed = pd.Series(governed, index=base_pos.index)
        eq = pd.Series(equity[1:], index=base_pos.index)

        targets[tf] = governed
        save_parquet(pd.DataFrame({"target": governed, "equity_ungoverned_proxy": eq}),
                     outdir / f"target_positions_{tf}.parquet")

        # ---- risk report ----
        strat_r = (governed.shift(1).fillna(0) * ret.reindex(governed.index).fillna(0)).values
        mdd = abs(max_drawdown(np.cumprod(1 + strat_r)))
        daily = pd.Series(strat_r, index=governed.index).resample("1D").sum()
        worst_daily = float(daily.min()) if len(daily) else 0.0
        risk_report[tf] = {
            "max_dd": round(float(mdd), 4),
            "cvar_975": round(cvar(strat_r, risk["cvar_alpha"]), 5),
            "evt": evt_pot_tail(strat_r),
            "worst_daily": round(worst_daily, 4),
            "max_position": round(float(governed.abs().max()), 3),
            "median_position": round(float(governed.abs().replace(0, np.nan).median() or 0), 3),
        }
        sizing_diag[tf] = {"mean_abs_pos": round(float(governed.abs().mean()), 4),
                           "pct_bars_in_market": round(float((governed.abs() > 1e-6).mean()), 4)}
        ok = (mdd <= risk["max_drawdown_limit"] + 1e-9) and (worst_daily >= -risk["daily_loss_limit"] - 1e-9)
        all_ok = all_ok and ok
        LOG.info("[%s] MaxDD=%.3f worstDaily=%.3f maxPos=%.2f -> %s",
                 tf, mdd, worst_daily, governed.abs().max(), "OK" if ok else "BREACH")

    save_json(risk_report, outdir / "risk_report.json")
    save_json(sizing_diag, outdir / "sizing_diagnostics.json")

    g = cfg["gates"]["phase5"]
    mdds = [risk_report[tf]["max_dd"] for tf in risk_report]
    worst = [risk_report[tf]["worst_daily"] for tf in risk_report]
    criteria = {
        "max_dd": {"value": round(max(mdds), 4) if mdds else 0.0,
                   "threshold": g["max_dd_all_paths"],
                   "pass": bool(mdds) and max(mdds) <= g["max_dd_all_paths"]},
        "max_daily_loss": {"value": round(-min(worst), 4) if worst else 0.0,
                           "threshold": g["max_daily_loss"],
                           "pass": bool(worst) and -min(worst) <= g["max_daily_loss"]},
    }
    return write_gate(5, outdir, criteria, "PROCEED_TO_PHASE_6",
                      artifacts=[f"results_phase5/target_positions_{tf}.parquet" for tf in targets],
                      notes="Layered sizing; path-dependent DD governor; EVT/CVaR tail risk.")


if __name__ == "__main__":
    main()
