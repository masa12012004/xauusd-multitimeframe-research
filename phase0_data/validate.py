"""
phase0_data/validate.py — data integrity battery (STRATEGY.md §2.3) and the
spread profile from tick data. Produces the clean canonical parquet files and
data_quality_report.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_costs, save_yaml, save_parquet,
                          load_parquet, save_json, get_logger, CONFIG_DIR)

LOG = get_logger("phase0_validate")

TF_MINUTES = {"D1": 1440, "H4": 240, "H1": 60, "M30": 30, "M15": 15, "M5": 5, "M1": 1}


def to_close_labeled(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """MT5 stamps every bar with its OPEN time: the bar labelled 10:00 on M15
    spans 10:00-10:15 and is only complete at 10:15. Indexing it at 10:00 and
    reading its close would be LOOKAHEAD (§3.3).

    We therefore shift the index forward by one bar-width so the timestamp is
    the moment the bar's information actually exists. Everything downstream
    (features, labels, backtest) is causal w.r.t. this convention, and higher
    timeframes then reconcile exactly against aggregated lower ones."""
    out = df.copy()
    out.index = out.index + pd.Timedelta(minutes=TF_MINUTES[tf])
    out.index.name = "time"
    return out


def ohlc_consistency(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    bad = (df["low"] > df[["open", "close", "high"]].min(axis=1) + 1e-9) | \
          (df["high"] < df[["open", "close", "low"]].max(axis=1) - 1e-9)
    return df[~bad], int(bad.sum())


def dedupe_monotonic(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    n0 = len(df)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df, n0 - len(df)


def break_hours(df: pd.DataFrame, tf: str) -> set:
    """Detect the broker's daily maintenance-break hour(s) (UTC): the hour(s)
    whose bar count is < 50% of the median hour. Gold has a ~1h daily break
    near 21:00-22:00 UTC. D1 has none."""
    if TF_MINUTES[tf] > 60:      # only meaningful when a bar is expected every hour
        return set()
    counts = df.groupby(df.index.hour).size().reindex(range(24), fill_value=0)
    med = counts[counts > 0].median()
    if not np.isfinite(med) or med == 0:
        return set()
    # 0.75 (not 0.5): on M30 a one-hour break removes exactly HALF that hour's
    # bars, which a 0.5 threshold misses by a hair. Bar counts per hour are
    # otherwise near-uniform (a bar forms regardless of volume), so 0.75 does
    # not produce false positives.
    return set(int(h) for h, c in counts.items() if c < 0.75 * med)


def thin_days(df: pd.DataFrame, tf: str) -> set:
    """Dates with far fewer bars than normal — market holidays and half-days
    (Christmas, New Year, Thanksgiving, Good Friday...). Gaps on these days are
    legitimate absences, not feed corruption."""
    if TF_MINUTES[tf] >= 1440:
        return set()
    per_day = df.groupby(df.index.normalize()).size()
    if per_day.empty:
        return set()
    med = per_day.median()
    return set(per_day[per_day < 0.6 * med].index)


def detect_gaps(df: pd.DataFrame, tf: str, brk: set, thin: set) -> dict:
    """Classify every gap larger than one bar-width.

    EXPECTED: weekend/long stop (>=23h), the daily maintenance break, or a
    thin/holiday session. Everything else is UNEXPLAINED and reported both as
    a count and as a fraction of bars (the gate uses the fraction — a handful
    of odd gaps in 2M bars is normal broker behaviour, not a data failure)."""
    step = pd.Timedelta(minutes=TF_MINUTES[tf])
    idx = df.index
    dt = idx.to_series().diff()
    big_mask = (dt > step * 1.5).values
    n_weekend = n_break = n_holiday = unexplained = 0
    max_unexpl = 0
    unexpl_sizes = []
    for p in np.where(big_mask)[0]:
        prev_ts, cur_ts = idx[p - 1], idx[p]
        gap = cur_ts - prev_ts
        n_bars = int(gap / step)
        if gap >= pd.Timedelta(hours=23):
            n_weekend += 1
        elif prev_ts.hour in brk or cur_ts.hour in brk or (prev_ts.hour + 1) % 24 in brk:
            n_break += 1
        elif prev_ts.normalize() in thin or cur_ts.normalize() in thin:
            n_holiday += 1
        else:
            unexplained += 1
            unexpl_sizes.append(n_bars)
            max_unexpl = max(max_unexpl, n_bars)
    return {
        "n_gaps": int(big_mask.sum()),
        "n_weekend_or_holiday": n_weekend,
        "n_daily_break": n_break,
        "n_thin_session": n_holiday,
        "n_unexplained": unexplained,
        "unexplained_frac": float(unexplained / max(len(df), 1)),
        "max_unexplained_bars": max_unexpl,
        "p99_unexplained_bars": int(np.quantile(unexpl_sizes, 0.99)) if unexpl_sizes else 0,
        "break_hours_utc": sorted(brk),
        "n_thin_days": len(thin),
    }


def jump_flags(df: pd.DataFrame, sigma: float = 10.0) -> int:
    r = np.log(df["close"]).diff()
    vol = r.rolling(100, min_periods=20).std()
    z = (r / vol).abs()
    return int((z > sigma).sum())


def coverage(df: pd.DataFrame, tf: str, brk: set) -> float:
    """Fraction of expected weekday bars present, EXCLUDING the daily
    maintenance break hour(s). Weekends are already excluded. Remaining
    shortfall (~1-3%) reflects market holidays, which are legitimately absent."""
    if df.empty:
        return 0.0
    step = pd.Timedelta(minutes=TF_MINUTES[tf])
    full = pd.date_range(df.index.min(), df.index.max(), freq=step, tz="UTC")
    full = full[full.dayofweek < 5]
    if brk:
        full = full[~np.isin(full.hour, list(brk))]
        actual = int((~np.isin(df.index.hour, list(brk))).sum())
    else:
        actual = len(df)
    return float(actual / max(len(full), 1))


PAIRS = [("M5", "M15", "15min", 3), ("M15", "H1", "1h", 4), ("H1", "H4", "4h", 4)]


def cross_tf_reconcile(clean: dict[str, pd.DataFrame]) -> dict:
    """Aggregate a lower TF up and compare closes to the native higher TF.

    Both sides are CLOSE-LABELED, so bin (t-step, t] labelled t lines up with
    the native bar stamped t. Only bins with the full complement of sub-bars
    are compared — a bin missing sub-bars (daily break, holiday, thin session)
    is an absence, not a data-integrity mismatch."""
    res = {}
    for lo, hi, freq, n_sub in PAIRS:
        if lo not in clean or hi not in clean:
            continue
        a, b = clean[lo], clean[hi]
        if a.empty or b.empty:
            continue
        agg = a.resample(freq, label="right", closed="right").agg(
            close=("close", "last"), n=("close", "size")).dropna(subset=["close"])
        agg = agg[agg["n"] == n_sub]                    # complete bins only
        j = agg.join(b[["close"]].rename(columns={"close": "native"}), how="inner")
        if j.empty:
            res[f"{lo}_to_{hi}"] = {"checked": 0, "mismatch_frac": 0.0,
                                    "note": "no complete overlapping bins"}
            continue
        mismatch = (j["close"] - j["native"]).abs() > 0.01
        res[f"{lo}_to_{hi}"] = {"checked": int(len(j)),
                                "mismatch_frac": float(mismatch.mean())}
    return res


def build_spread_profile(costs: dict) -> dict:
    raw = ROOT / load_config()["data"]["raw_dir"]
    tickpath = raw / "XAUUSD_ticks.parquet"
    if not tickpath.exists():
        LOG.warning("No ticks -> using fallback spread. M1/M5 LOW_CONFIDENCE.")
        return {"measured": False}
    ticks = load_parquet(tickpath)
    by_hour = ticks.groupby(ticks.index.hour)["spread_cents"].median()
    by_dow = ticks.groupby(ticks.index.dayofweek)["spread_cents"].median()
    costs["spread_cents"]["by_hour"] = {int(k): round(float(v), 3) for k, v in by_hour.items()}
    costs["spread_cents"]["by_dow"] = {int(k): round(float(v), 3) for k, v in by_dow.items()}
    median_spread = float(ticks["spread_cents"].median())
    commission_cents = costs["commission"]["per_lot_round_trip_usd"]  # approx per 0.01 lot terms
    rt = median_spread + 2 * costs["slippage_cents"]["normal_median"]
    costs["round_trip_cost_cents"]["measured"] = round(rt, 2)
    costs["measured"] = True
    save_yaml(costs, CONFIG_DIR / "costs.yaml")
    LOG.info("Spread profile written. median=%.1fc round_trip=%.1fc", median_spread, rt)
    return {"measured": True, "median_spread_cents": median_spread,
            "round_trip_cents": rt}


def main():
    cfg = load_config()
    costs = load_costs()
    raw = ROOT / cfg["data"]["raw_dir"]
    clean_dir = ROOT / cfg["data"]["clean_dir"]
    clean_dir.mkdir(parents=True, exist_ok=True)

    report = {"timeframes": {}}
    clean = {}
    for tf in TF_MINUTES:
        p = raw / f"XAUUSD_{tf}.parquet"
        if not p.exists():
            report["timeframes"][tf] = {"present": False}
            continue
        df = load_parquet(p)
        df, n_dup = dedupe_monotonic(df)
        df, n_bad = ohlc_consistency(df)
        df = to_close_labeled(df, tf)      # MT5 open-labeled -> close-labeled (causal)
        brk = break_hours(df, tf)
        thin = thin_days(df, tf)
        gaps = detect_gaps(df, tf, brk, thin)
        n_jumps = jump_flags(df)
        cov = coverage(df, tf, brk)
        clean[tf] = df
        save_parquet(df, clean_dir / f"XAUUSD_{tf}.parquet")
        report["timeframes"][tf] = {
            "present": True, "bars": int(len(df)),
            "start": str(df.index.min()), "end": str(df.index.max()),
            "dupes_removed": n_dup, "ohlc_violations": n_bad,
            "coverage": round(cov, 5), "jumps_10sigma": n_jumps, "gaps": gaps,
        }
        LOG.info("%s: %d bars cov=%.3f | gaps: wknd=%d break=%d thin=%d "
                 "UNEXPL=%d (%.3f%%, max %d bars) | jumps=%d",
                 tf, len(df), cov, gaps["n_weekend_or_holiday"], gaps["n_daily_break"],
                 gaps["n_thin_session"], gaps["n_unexplained"],
                 100 * gaps["unexplained_frac"], gaps["max_unexplained_bars"], n_jumps)

    report["cross_tf"] = cross_tf_reconcile(clean)
    for k, v in report["cross_tf"].items():
        LOG.info("cross-TF %s: %d bins checked, mismatch=%.5f",
                 k, v.get("checked", 0), v.get("mismatch_frac", 0.0))
    report["spread"] = build_spread_profile(costs)
    save_json(report, ROOT / "results_phase0" / "data_quality_report.json")
    LOG.info("Validation complete -> data_quality_report.json")
    return report


if __name__ == "__main__":
    main()
