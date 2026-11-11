"""
phase0_data/run_phase0.py — orchestrates Phase 0 and writes PHASE0_GATE.json.

Steps: fetch (MT5) -> validate -> viability screen -> gate.
If MT5 is unavailable but clean parquet already exists, fetch is skipped so
downstream phases can be developed/tested on already-fetched data.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import load_config, write_gate, get_logger, load_parquet
from phase0_data import validate, viability

LOG = get_logger("phase0")


def _have_clean(cfg) -> bool:
    clean = ROOT / cfg["data"]["clean_dir"]
    return any((clean / f"XAUUSD_{tf}.parquet").exists() for tf in cfg["timeframes"])


def main():
    cfg = load_config()
    (ROOT / "results_phase0").mkdir(exist_ok=True)

    # 1. Fetch (only if MT5 present); tolerate absence for downstream dev.
    try:
        from phase0_data import mt5_fetch
        if mt5_fetch.mt5 is not None:
            mt5_fetch.main()
        else:
            LOG.warning("MT5 not importable — skipping fetch (dev mode).")
    except SystemExit as e:
        LOG.error("Fetch failed: %s", e)
        if not _have_clean(cfg):
            return write_gate(0, ROOT / "results_phase0",
                              {"fetch": {"value": "FAILED", "pass": False}},
                              "PROCEED_TO_PHASE_1")

    # 2. Validate + 3. Viability
    qr = validate.main()
    vs = viability.main()

    # 4. Gate criteria (STRATEGY.md §2.4)
    g = cfg["gates"]["phase0"]
    present = [tf for tf in qr["timeframes"] if qr["timeframes"][tf].get("present")]
    h1_plus = [tf for tf in ("D1", "H4", "H1") if tf in present]
    covs = [qr["timeframes"][tf]["coverage"] for tf in h1_plus]
    min_cov = min(covs) if covs else 0.0

    # worst cross-TF reconciliation across all checked pairs
    xtf_all = qr.get("cross_tf", {})
    worst_xtf = max((v.get("mismatch_frac", 0.0) for v in xtf_all.values()), default=0.0)

    # unexplained gaps as a FRACTION of bars, worst across timeframes. A few
    # odd gaps in 2M M1 bars is normal broker behaviour, not a data failure.
    worst_gap_frac = max((qr["timeframes"][tf]["gaps"]["unexplained_frac"]
                          for tf in present), default=0.0)

    criteria = {
        "coverage_h1_plus": {"value": round(min_cov, 4),
                             "threshold": g["min_coverage_h1_plus"],
                             "pass": min_cov >= g["min_coverage_h1_plus"]},
        "cross_tf_reconcile": {"value": round(worst_xtf, 6),
                               "threshold": g["max_cross_tf_mismatch"],
                               "pass": worst_xtf <= g["max_cross_tf_mismatch"]},
        "unexplained_gap_frac": {"value": round(worst_gap_frac, 5),
                                 "threshold": g["max_unexplained_gap_frac"],
                                 "pass": worst_gap_frac <= g["max_unexplained_gap_frac"]},
        "signal_timeframes_exist": {"value": len(vs["signal_timeframes"]),
                                    "threshold": 1,
                                    "pass": len(vs["signal_timeframes"]) >= 1},
    }
    notes = (f"Signal TFs: {vs['signal_timeframes']}. "
             f"Spread measured={vs.get('measured_spread_cents')}c. "
             f"Bars close-labeled (MT5 open-labeled input shifted +1 bar).")
    gate = write_gate(0, ROOT / "results_phase0", criteria,
                      "PROCEED_TO_PHASE_1",
                      artifacts=["results_phase0/clean", "results_phase0/viability_screen.json"],
                      notes=notes)
    if gate["status"] != "PASS":
        LOG.error("PHASE 0 GATE FAILED — failing criteria:")
        for k, c in criteria.items():
            if not c["pass"]:
                LOG.error("   %-24s value=%s  threshold=%s", k, c["value"], c["threshold"])
        LOG.error("Full detail: results_phase0/data_quality_report.json")
    return gate


if __name__ == "__main__":
    main()
