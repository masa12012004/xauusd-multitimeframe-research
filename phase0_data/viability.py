"""
phase0_data/viability.py — §0.5 timeframe viability screen.

edge_to_cost(TF) = median bar range (cents) / round-trip cost (cents).
A ratio < min (default 2.0) means the TF is not signal-generating at the
measured spread. M1 is demoted by design; M5 is provisional and dropped if
measured spread exceeds the configured cap.

This is run BEFORE any model is written. The data decides which TFs survive.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import load_config, load_costs, load_parquet, save_json, get_logger

LOG = get_logger("phase0_viability")


def median_bar_range_cents(df: pd.DataFrame) -> float:
    rng = (df["high"] - df["low"]) / 0.01  # cents
    return float(rng.median())


def main():
    cfg = load_config()
    costs = load_costs()
    clean = ROOT / cfg["data"]["clean_dir"]

    rt = costs["round_trip_cost_cents"].get("measured") \
        or costs["round_trip_cost_cents"]["fallback"]
    measured_spread = None
    if costs.get("measured"):
        measured_spread = float(np.median(list(
            costs["spread_cents"]["by_hour"].values()))) \
            if costs["spread_cents"]["by_hour"] else None

    min_ratio = cfg["viability"]["min_edge_to_cost_ratio"]
    m5_cap = cfg["viability"]["m5_max_spread_cents"]

    result = {"round_trip_cost_cents": rt, "min_ratio": min_ratio,
              "measured_spread_cents": measured_spread, "timeframes": {}}

    for tf in cfg["timeframes"]:
        p = clean / f"XAUUSD_{tf}.parquet"
        if not p.exists():
            result["timeframes"][tf] = {"present": False, "verdict": "MISSING"}
            continue
        df = load_parquet(p)
        mbr = median_bar_range_cents(df)
        ratio = mbr / rt
        # config intent
        status = cfg["timeframes"][tf].get("status")
        role = cfg["timeframes"][tf]["role"]

        if tf == "M1" or status == "no_signal":
            verdict = "SUPPORT_ONLY"          # fill resolution + microstructure
        elif tf == "M5" and measured_spread is not None and measured_spread > m5_cap:
            verdict = "DROPPED_SPREAD"
        elif ratio < min_ratio:
            verdict = "NOT_TRADEABLE"
        elif ratio < min_ratio * 1.5:
            verdict = "MARGINAL"
        else:
            verdict = "VIABLE"

        result["timeframes"][tf] = {
            "present": True, "role": role,
            "median_bar_range_cents": round(mbr, 2),
            "edge_to_cost_ratio": round(ratio, 3),
            "verdict": verdict,
        }
        LOG.info("%s: range=%.1fc ratio=%.2f -> %s", tf, mbr, ratio, verdict)

    survivors = [tf for tf, v in result["timeframes"].items()
                 if v.get("verdict") in ("VIABLE", "MARGINAL")]
    result["signal_timeframes"] = survivors
    LOG.info("Signal-generating timeframes: %s", survivors)
    save_json(result, ROOT / "results_phase0" / "viability_screen.json")
    return result


if __name__ == "__main__":
    main()
