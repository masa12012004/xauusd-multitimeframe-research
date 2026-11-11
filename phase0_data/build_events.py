"""
phase0_data/build_events.py — generate the recurring Tier-1 macro-event skeleton
(NFP, CPI, PCE) across the sample window so the event blackout works in the
backtest. FOMC decision dates are NOT periodic — paste them in manually or
extend `FOMC_DATES` below.

NFP  = first Friday of the month, 13:30 UTC (12:30 in US winter is 13:30 UTC-ish;
       adjust for DST if you need minute precision).
CPI  = ~13th of month, 13:30 UTC (release day varies — treat as a blackout day).
PCE  = last business day area, ~last Friday, 13:30 UTC.

This is a convenience skeleton; for production replace with a real economic
calendar export (e.g. from your data vendor).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FOMC_DATES = [  # paste real FOMC decision datetimes (UTC, 18:00-19:00 typical)
    # "2024-01-31T19:00:00Z", ...
]


def month_first_friday(year, month):
    d = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    while d.dayofweek != 4:
        d += pd.Timedelta(days=1)
    return d + pd.Timedelta(hours=13, minutes=30)


def month_last_friday(year, month):
    d = (pd.Timestamp(year=year, month=month, day=1, tz="UTC") + pd.offsets.MonthEnd(0))
    while d.dayofweek != 4:
        d -= pd.Timedelta(days=1)
    return d.normalize() + pd.Timedelta(hours=13, minutes=30)


def main(years_back=6):
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=int(years_back * 365.25))
    rows = []
    for ts in pd.date_range(start, end, freq="MS", tz="UTC"):
        y, m = ts.year, ts.month
        rows.append((month_first_friday(y, m), "NFP", 1, "auto"))
        rows.append((pd.Timestamp(y, m, 13, 13, 30, tz="UTC"), "CPI", 1, "auto_approx"))
        rows.append((month_last_friday(y, m), "PCE", 1, "auto_approx"))
    for f in FOMC_DATES:
        rows.append((pd.Timestamp(f), "FOMC", 1, "manual"))
    df = pd.DataFrame(rows, columns=["timestamp_utc", "event", "tier", "note"])
    df = df.sort_values("timestamp_utc")
    out = ROOT / "config" / "events.csv"
    with open(out, "w") as fh:
        fh.write("timestamp_utc,event,tier,note\n")
        fh.write("# auto-generated recurring skeleton; add real FOMC dates in build_events.py\n")
        for _, r in df.iterrows():
            fh.write(f"{r.timestamp_utc.isoformat()},{r.event},{r.tier},{r.note}\n")
    print(f"Wrote {len(df)} events -> {out}")


if __name__ == "__main__":
    main()
