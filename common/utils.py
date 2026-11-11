"""
common/utils.py — shared infrastructure for the XAUUSD system.

Contains:
  - config loading (single source of truth)
  - IO helpers (parquet/json)
  - gate read/write mechanism
  - PhaseComponent base class (fit / transform / state_hash) for the
    Global Fitting Protocol (STRATEGY.md §0.6)
  - trial-ledger increment (Deflated Sharpe multiple-testing accounting)
  - deterministic seeding
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import warnings

# Benign sklearn/joblib interaction: sklearn's own estimators call
# `sklearn.utils.parallel.delayed` under plain joblib.Parallel when n_jobs=-1,
# and sklearn then warns that thread-local config may not propagate to workers.
# We set no thread-local sklearn config, so nothing is lost — it just floods
# the log with one warning per worker per fold. Silenced by message, so any
# OTHER sklearn warning still surfaces.
warnings.filterwarnings(
    "ignore",
    message=r".*should be used with .*sklearn\.utils\.parallel\.Parallel.*",
    category=UserWarning,
)
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

TIMEFRAMES = ["D1", "H4", "H1", "M30", "M15", "M5", "M1"]

# Realized-vol forecast horizon per timeframe, in BARS. Phase 3 forecasts the
# RV over the next VOL_WINDOW[tf] bars, so any consumer converting that to a
# PER-BAR sigma must divide by sqrt(VOL_WINDOW[tf]) — hence one definition
# shared by Phases 3, 4 and 6 rather than a hard-coded constant in each.
VOL_WINDOW = {"D1": 5, "H4": 6, "H1": 12, "M30": 16, "M15": 24, "M5": 36, "M1": 60}

# Bars per year, used for annualising Sharpe and vol per timeframe.
BARS_PER_YEAR = {"D1": 252, "H4": 252 * 6, "H1": 252 * 24, "M30": 252 * 48,
                 "M15": 252 * 96, "M5": 252 * 288, "M1": 252 * 1440}


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(LOG_DIR / f"{name}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


LOG = get_logger("utils")


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else CONFIG_DIR / "config.yaml"
    if yaml is None:
        raise RuntimeError("pyyaml not installed. pip install pyyaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_costs(path: str | Path | None = None) -> dict:
    path = Path(path) if path else CONFIG_DIR / "costs.yaml"
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(obj: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------
def _parquet_engine() -> str | None:
    for eng in ("pyarrow", "fastparquet"):
        try:
            __import__(eng)
            return eng
        except ImportError:
            continue
    return None


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Write parquet where an engine exists; otherwise fall back to pickle
    (same path). Real runs on the trading machine install pyarrow and get
    true parquet; the cloud dev/test env uses the pickle fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _parquet_engine():
        df.to_parquet(path)
    else:
        df.to_pickle(path)  # keeps the .parquet name; load_parquet detects it


def load_parquet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if _parquet_engine():
        try:
            return pd.read_parquet(path)
        except Exception:
            pass
    return pd.read_pickle(path)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(obj: Any) -> str:
    return hashlib.sha256(str(obj).encode()).hexdigest()


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------
def seed_everything(seed: int = 0, deterministic_torch: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# --------------------------------------------------------------------------
# Gate mechanism (STRATEGY.md §1.2)
# --------------------------------------------------------------------------
def write_gate(phase: int, results_dir: str | Path, criteria: dict,
               next_action: str, artifacts: list | None = None,
               notes: str = "") -> dict:
    """criteria: {name: {"value":.., "threshold":.., "pass":bool}}"""
    status = "PASS" if all(c.get("pass", False) for c in criteria.values()) else "FAIL"
    gate = {
        "phase": phase,
        "timestamp": utcnow_iso(),
        "status": status,
        "criteria": criteria,
        "next_action": next_action if status == "PASS" else "HALT_AND_DIAGNOSE",
        "artifacts": artifacts or [],
        "notes": notes,
    }
    save_json(gate, Path(results_dir) / f"PHASE{phase}_GATE.json")
    LOG.info("PHASE%d gate: %s", phase, status)
    if status != "PASS":
        failing = {k: v for k, v in criteria.items() if not v.get("pass", False)}
        LOG.warning("PHASE%d failing criteria (%d of %d):",
                    phase, len(failing), len(criteria))
        for k, c in failing.items():
            LOG.warning("    %-26s value=%-12s threshold=%s",
                        k, c.get("value"), c.get("threshold"))
    return gate


def read_gate(phase: int, results_dir: str | Path) -> dict | None:
    p = Path(results_dir) / f"PHASE{phase}_GATE.json"
    return load_json(p) if p.exists() else None


def gate_passed(phase: int, results_dir: str | Path) -> bool:
    g = read_gate(phase, results_dir)
    return bool(g and g.get("status") == "PASS")


# --------------------------------------------------------------------------
# Trial ledger — cumulative multiple-testing counter (§9B)
# --------------------------------------------------------------------------
def increment_trials(n: int = 1, reason: str = "") -> int:
    path = CONFIG_DIR / "trial_ledger.json"
    ledger = load_json(path) if path.exists() else {"total": 0, "history": []}
    ledger["total"] += n
    ledger["history"].append({"ts": utcnow_iso(), "n": n, "reason": reason,
                              "cum": ledger["total"]})
    save_json(ledger, path)
    return ledger["total"]


def load_signal_timeframes(cfg: dict | None = None) -> list[str]:
    """Signal-generating timeframes from the Phase 0 viability screen.

    Centralised because every phase needs it, and because the old inline
    `json.load(open(path))` both leaked a file handle (ResourceWarning) and
    silently degraded to ['H1'] when the file was missing — which looks like
    'the other timeframes found nothing' rather than 'the file wasn't there'.
    """
    cfg = cfg or load_config()
    path = ROOT / "results_phase0" / "viability_screen.json"
    if path.exists():
        tfs = load_json(path).get("signal_timeframes", [])
        if tfs:
            return tfs
        LOG.warning("viability_screen.json lists no signal timeframes.")
    else:
        LOG.warning("viability_screen.json missing — run Phase 0 first. "
                    "Falling back to config timeframes excluding no_signal ones.")
    return [tf for tf, spec in cfg["timeframes"].items()
            if spec.get("status") != "no_signal"]


def get_trial_count() -> int:
    path = CONFIG_DIR / "trial_ledger.json"
    return load_json(path)["total"] if path.exists() else 0


# --------------------------------------------------------------------------
# PhaseComponent base (Global Fitting Protocol §0.6)
# --------------------------------------------------------------------------
@dataclass
class PhaseComponent:
    """Every fitted object in every phase subclasses this. The orchestrator
    re-fits each component INSIDE each walk-forward fold; nothing crosses the
    fold boundary except code and hyperparameter search ranges.

    Subclasses must set self._params and self._train_window in fit()."""
    code_version: str = "1.1"
    _params: dict = field(default_factory=dict)
    _train_window: tuple | None = None
    _fitted: bool = False

    def fit(self, data: pd.DataFrame, data_up_to: pd.Timestamp) -> "PhaseComponent":
        raise NotImplementedError

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def state_hash(self) -> str:
        payload = {
            "cls": type(self).__name__,
            "code_version": self.code_version,
            "train_window": [str(x) for x in (self._train_window or ())],
            "params": self._params,
        }
        return sha256(json.dumps(payload, sort_keys=True, default=_json_default))
