"""
orchestrator.py — reads GATE files and controls phase progression.

The "AI reads the outputs and moves forward if good" mechanism, made explicit
and auditable. Refuses to run phase n+1 unless PHASE{n}_GATE.json.status==PASS.

Usage:
    python orchestrator.py --phase 0            # run one phase
    python orchestrator.py --all                # run 0..6, halt on first FAIL
    python orchestrator.py --from 3 --to 6
    python orchestrator.py --status             # print all gate statuses
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from common.utils import get_logger, read_gate, gate_passed

LOG = get_logger("orchestrator")
ROOT = Path(__file__).resolve().parent

# phase -> (module, results_dir, entrypoint)
PHASES = {
    0: ("phase0_data.run_phase0",       "results_phase0"),
    1: ("phase1_features.run_phase1",   "results_phase1"),
    2: ("phase2_regime.run_phase2",     "results_phase2"),
    3: ("phase3_baselines.run_phase3",  "results_phase3"),
    4: ("phase4_models.run_phase4",     "results_phase4"),
    5: ("phase5_portfolio.run_phase5",  "results_phase5"),
    6: ("phase6_backtest.run_phase6",   "results_phase6"),
}


def run_phase(n: int, force: bool = False) -> bool:
    if n > 0 and not gate_passed(n - 1, ROOT / PHASES[n - 1][1]):
        if not force:
            LOG.error("Refusing Phase %d: Phase %d gate is not PASS. "
                      "(Use --force to run anyway for diagnostics — results are "
                      "NOT deployable.)", n, n - 1)
            return False
        LOG.warning("--force: running Phase %d despite Phase %d gate failure. "
                    "Output is DIAGNOSTIC ONLY, not deployable.", n, n - 1)
    mod_name, results_dir = PHASES[n]
    LOG.info("=== Running Phase %d (%s) ===", n, mod_name)
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as e:
        LOG.error("Phase %d module not found: %s", n, e)
        return False
    gate = mod.main()  # each run_phaseN exposes main() -> gate dict
    ok = bool(gate and gate.get("status") == "PASS")
    LOG.info("Phase %d finished: %s", n, gate.get("status") if gate else "NO_GATE")
    return ok


def print_status():
    for n, (_, rd) in PHASES.items():
        g = read_gate(n, ROOT / rd)
        status = g["status"] if g else "—"
        LOG.info("Phase %d: %s", n, status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--from", dest="frm", type=int, default=0)
    ap.add_argument("--to", type=int, default=6)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="run downstream phases even if a gate failed "
                         "(diagnostic only, results are not deployable)")
    args = ap.parse_args()

    if args.status:
        print_status(); return
    if args.phase is not None:
        sys.exit(0 if run_phase(args.phase, args.force) else 1)
    if args.all:
        args.frm, args.to = 0, 6
    for n in range(args.frm, args.to + 1):
        if not run_phase(n, args.force):
            LOG.error("Halting at Phase %d. Gate detail: results_phase%d/PHASE%d_GATE.json",
                      n, n, n)
            if n < 6:
                LOG.error("To continue anyway for diagnostics (NOT deployable): "
                          "python orchestrator.py --from %d --to 6 --force", n + 1)
            sys.exit(1)
    LOG.info("All requested phases passed.")


if __name__ == "__main__":
    main()
