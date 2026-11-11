"""
phase0_data/mt5_fetch.py — pull maximum available history (capped to the
configured window: 5-6 years per user requirement) for all 7 timeframes
from a local MetaTrader 5 terminal, plus recent ticks for the cost model.

Runs on the Windows machine where MT5 is installed and logged in.

Key techniques (STRATEGY.md §2.2):
  - symbol auto-detection across broker naming variants
  - chunked BACKWARD pagination via copy_rates_from to beat single-call caps
  - dedupe on 'time'
  - copy_ticks_range for the recent window -> true spread
  - persist symbol_info spec + swaps into costs.yaml
  - broker-server-time -> UTC verification via daily volume trough (~21-22 UTC)
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, save_yaml, save_parquet,
                          save_json, get_logger, CONFIG_DIR)

LOG = get_logger("phase0_fetch")

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


# MT5 timeframe constants (resolved lazily so the module imports on Linux too)
def _tf_map():
    return {
        "D1":  mt5.TIMEFRAME_D1,
        "H4":  mt5.TIMEFRAME_H4,
        "H1":  mt5.TIMEFRAME_H1,
        "M30": mt5.TIMEFRAME_M30,
        "M15": mt5.TIMEFRAME_M15,
        "M5":  mt5.TIMEFRAME_M5,
        "M1":  mt5.TIMEFRAME_M1,
    }


def init_mt5() -> bool:
    if mt5 is None:
        LOG.error("MetaTrader5 package not importable. `pip install MetaTrader5` "
                  "(Windows only) and run inside the MT5 python env.")
        return False
    if not mt5.initialize():
        LOG.error("mt5.initialize() failed: %s", mt5.last_error())
        return False
    info = mt5.terminal_info()
    acct = mt5.account_info()
    LOG.info("MT5 connected. terminal=%s build=%s", getattr(info, "name", "?"),
             getattr(info, "build", "?"))
    if acct is None:
        LOG.warning("No account_info — terminal may not be logged in. "
                    "History may still be available.")
    else:
        LOG.info("MT5 account session available; identifiers omitted from logs.")
    return True


def resolve_symbol(cfg: dict) -> str | None:
    """Find the broker's actual gold symbol from the candidate list."""
    cands = [cfg["symbol"]] + cfg.get("symbol_candidates", [])
    all_syms = {s.name for s in (mt5.symbols_get() or [])}
    for c in cands:
        if c in all_syms:
            if mt5.symbol_select(c, True):
                LOG.info("Resolved gold symbol: %s", c)
                return c
    # fuzzy fallback: anything containing XAU or GOLD
    for s in all_syms:
        u = s.upper()
        if "XAU" in u or "GOLD" in u:
            if mt5.symbol_select(s, True):
                LOG.info("Fuzzy-resolved gold symbol: %s", s)
                return s
    LOG.error("No gold symbol found. Available (sample): %s",
              list(sorted(all_syms))[:20])
    return None


def fetch_rates_backward(symbol: str, tf_const, start: datetime,
                         chunk: int = 20000) -> pd.DataFrame:
    """Walk backward from now to `start` in chunks; dedupe on time."""
    frames = []
    cursor = datetime.now(timezone.utc) + timedelta(days=2)  # a bit into future
    guard = 0
    while cursor > start and guard < 5000:
        rates = mt5.copy_rates_from(symbol, tf_const, cursor, chunk)
        if rates is None or len(rates) == 0:
            LOG.info("  no more data before %s (err=%s)", cursor, mt5.last_error())
            break
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        frames.append(df)
        oldest = df["time"].min()
        if oldest <= start:
            break
        if oldest >= cursor:  # no progress -> broker cap reached
            break
        cursor = oldest.to_pydatetime()
        guard += 1
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True).drop_duplicates("time")
    out = out.sort_values("time").reset_index(drop=True)
    start_ts = pd.Timestamp(start)          # start is already tz-aware (UTC)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    out = out[out["time"] >= start_ts]
    return out


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cols = {"time": "time", "open": "open", "high": "high", "low": "low",
            "close": "close", "tick_volume": "tick_volume",
            "real_volume": "real_volume", "spread": "spread"}
    keep = {k: v for k, v in cols.items() if k in df.columns}
    out = df[list(keep)].rename(columns=keep).set_index("time")
    for c in ["open", "high", "low", "close"]:
        out[c] = out[c].astype("float64")
    for c in ["tick_volume", "real_volume", "spread"]:
        if c in out:
            out[c] = out[c].astype("float64")
    return out


def _reduce_ticks_to_hourly(ticks) -> pd.DataFrame:
    """Collapse a raw tick chunk to an hourly spread summary so we never hold
    tens of millions of rows. Returns hourly [spread_cents(median), tick_count,
    spread_p95]."""
    raw = pd.DataFrame(ticks)
    if raw.empty:
        return pd.DataFrame()
    tcol = "time_msc" if "time_msc" in raw.columns else "time"
    unit = "ms" if tcol == "time_msc" else "s"
    t = pd.to_datetime(raw[tcol].values, unit=unit, utc=True)
    bid = raw["bid"].values.astype("float64")
    ask = raw["ask"].values.astype("float64")
    del raw
    m = (bid > 0) & (ask > 0) & (ask >= bid)
    sp = pd.Series((ask[m] - bid[m]) / 0.01, index=t[m])
    del bid, ask, t
    if sp.empty:
        return pd.DataFrame()
    g = sp.resample("1h")
    hourly = pd.DataFrame({
        "spread_cents": g.median(),
        "tick_count": g.count(),
        "spread_p95": g.quantile(0.95),
    }).dropna(subset=["spread_cents"])
    return hourly


def fetch_ticks(symbol: str, months: int) -> pd.DataFrame:
    """Fetch ticks in MONTHLY chunks, reducing each chunk to an HOURLY spread
    summary immediately. Avoids both the terminal 'Out of memory' on a single
    multi-month call and the client-side memory blow-up of concatenating tens
    of millions of raw ticks. Returns a small hourly-indexed frame."""
    end = datetime.now(timezone.utc)
    frames = []
    cursor = end - timedelta(days=int(months * 30.5))
    while cursor < end:
        nxt = min(cursor + timedelta(days=30), end)
        ticks = mt5.copy_ticks_range(symbol, cursor, nxt, mt5.COPY_TICKS_ALL)
        if ticks is None or len(ticks) == 0:
            err = mt5.last_error()
            if err and err[0] == -3:                # OOM -> shrink to weekly
                wcur = cursor
                while wcur < nxt:
                    wend = min(wcur + timedelta(days=7), nxt)
                    wt = mt5.copy_ticks_range(symbol, wcur, wend, mt5.COPY_TICKS_ALL)
                    if wt is not None and len(wt):
                        h = _reduce_ticks_to_hourly(wt)
                        if not h.empty:
                            frames.append(h)
                    wcur = wend
            else:
                LOG.info("  ticks %s..%s empty (err=%s)", cursor.date(), nxt.date(), err)
        else:
            h = _reduce_ticks_to_hourly(ticks)
            if not h.empty:
                frames.append(h)
        del ticks
        LOG.info("  ticks reduced through %s (%d hourly rows so far)",
                 nxt.date(), sum(len(f) for f in frames))
        cursor = nxt
    if not frames:
        LOG.warning("No tick data at all. M1/M5 cost model -> LOW_CONFIDENCE.")
        return pd.DataFrame()
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def verify_timezone(d1: pd.DataFrame) -> dict:
    """Broker server time -> UTC sanity: daily volume trough should be ~21-22 UTC
    when using H1. For D1 we can only report the coverage window."""
    return {"d1_start": str(d1.index.min()), "d1_end": str(d1.index.max()),
            "note": "Verify H1 volume trough falls ~21-22 UTC in validate.py"}


def persist_symbol_spec(symbol: str):
    """Write instrument spec + swaps to costs.yaml (do not fabricate)."""
    info = mt5.symbol_info(symbol)
    if info is None:
        LOG.warning("symbol_info None for %s", symbol)
        return
    costs = load_costs()
    costs["instrument"].update({
        "point": info.point,
        "digits": info.digits,
        "trade_tick_value": info.trade_tick_value,
        "trade_contract_size": info.trade_contract_size,
        "volume_min": info.volume_min,
        "volume_step": info.volume_step,
        "volume_max": info.volume_max,
        "swap_long": info.swap_long,
        "swap_short": info.swap_short,
    })
    save_yaml(costs, CONFIG_DIR / "costs.yaml")
    LOG.info("symbol spec persisted: point=%s tick_value=%s swap_long=%s swap_short=%s",
             info.point, info.trade_tick_value, info.swap_long, info.swap_short)


def main():
    cfg = load_config()
    if not init_mt5():
        raise SystemExit("MT5 init failed — is the terminal running and logged in?")
    symbol = resolve_symbol(cfg)
    if symbol is None:
        mt5.shutdown()
        raise SystemExit("Gold symbol not found in Market Watch.")

    persist_symbol_spec(symbol)

    years = cfg["data"]["years_back"]
    start = datetime.now(timezone.utc) - timedelta(days=int(years * 365.25))
    LOG.info("Fetch window: %s .. now  (%d years)", start.date(), years)

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    tfmap = _tf_map()
    summary = {"symbol": symbol, "years_back": years, "timeframes": {}}

    for tf, const in tfmap.items():
        LOG.info("Fetching %s ...", tf)
        df = fetch_rates_backward(symbol, const, start)
        df = standardize(df)
        if df.empty:
            LOG.warning("  %s: EMPTY", tf)
            summary["timeframes"][tf] = {"bars": 0}
            continue
        save_parquet(df, raw_dir / f"XAUUSD_{tf}.parquet")
        df.reset_index().to_csv(raw_dir / f"XAUUSD_{tf}.csv", index=False)
        summary["timeframes"][tf] = {
            "bars": int(len(df)),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
        }
        LOG.info("  %s: %d bars  %s .. %s", tf, len(df),
                 df.index.min().date(), df.index.max().date())

    # ticks for cost model
    ticks = fetch_ticks(symbol, cfg["data"]["tick_months_back"])
    if not ticks.empty:
        save_parquet(ticks, raw_dir / "XAUUSD_ticks.parquet")
        summary["ticks"] = {"count": int(len(ticks)),
                            "start": str(ticks.index.min()),
                            "end": str(ticks.index.max())}
        LOG.info("Ticks: %d rows", len(ticks))
    else:
        summary["ticks"] = {"count": 0, "confidence": "LOW"}

    # timezone info
    if summary["timeframes"].get("D1", {}).get("bars", 0):
        d1 = pd.read_parquet(raw_dir / "XAUUSD_D1.parquet")
        summary["timezone_check"] = verify_timezone(d1)

    save_json(summary, ROOT / "results_phase0" / "fetch_summary.json")
    mt5.shutdown()
    LOG.info("Fetch complete. Summary -> results_phase0/fetch_summary.json")
    return summary


if __name__ == "__main__":
    main()
