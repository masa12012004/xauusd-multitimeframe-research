"""
common/synth.py — synthetic XAUUSD generator for pipeline testing WITHOUT MT5.

Produces rough-volatility-flavoured OHLC (fractional-Gaussian-driven log-vol,
Hurst ~0.13) with sessions, jumps, and weekend gaps, for all 7 timeframes.
NOT for research — only to exercise the code paths end-to-end and catch bugs.
Real runs use MT5 data via phase0_data/mt5_fetch.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF_MIN = {"D1": 1440, "H4": 240, "H1": 60, "M30": 30, "M15": 15, "M5": 5, "M1": 1}


def _fgn(n, H, rng):
    """Approximate fractional Gaussian noise via spectral method."""
    t = np.arange(n)
    # simple Cholesky-free approx: cumulative of scaled gaussian with long memory
    g = rng.standard_normal(n)
    w = np.array([(k + 1) ** (H - 0.5) for k in range(n)])
    w /= w.sum()
    return np.convolve(g, w[:200], mode="same")


def generate_m1(years=6, seed=0, start_price=1800.0):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").floor("min")
    idx = pd.date_range(end - pd.Timedelta(days=int(years * 365.25)), end,
                        freq="1min", tz="UTC")
    idx = idx[idx.dayofweek < 5]  # drop weekends
    n = len(idx)
    # rough log-vol (base ~ 2-3 bps/min, realistic for gold)
    logvol = -8.6 + 0.5 * _fgn(n, 0.13, rng)
    # session multiplier (London/NY higher)
    hour = idx.hour.values
    sess = 1.0 + 0.8 * ((hour >= 7) & (hour < 16)) + 0.5 * ((hour >= 12) & (hour < 16))
    vol = np.exp(logvol) * sess
    ret = rng.standard_normal(n) * vol
    # rare jumps
    jump = (rng.random(n) < 0.0002) * rng.standard_normal(n) * vol * 20
    ret += jump
    price = start_price * np.exp(np.cumsum(ret))
    spread_hl = vol * price * 0.5
    close = price
    open_ = np.r_[price[0], price[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.standard_normal(n)) * spread_hl
    low = np.minimum(open_, close) - np.abs(rng.standard_normal(n)) * spread_hl
    tv = (rng.gamma(2.0, 50, n) * sess).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "tick_volume": tv, "spread": np.full(n, 20.0)}, index=idx)


def build_all(years=6, seed=0, out_dir="results_phase0/raw"):
    """Emulate what MT5 actually hands us: OPEN-LABELED bars, a ~1h daily
    maintenance break, and thin holiday sessions. Higher TFs are aggregated
    the way the broker builds them (left-labeled, left-closed)."""
    from pathlib import Path
    from common.utils import save_parquet
    m1 = generate_m1(years, seed)
    rng = np.random.default_rng(seed + 99)

    # daily maintenance break: drop 21:00-21:59 UTC
    m1 = m1[m1.index.hour != 21]
    # holidays / half-days: keep only ~15% of bars on a few dates per year
    days = pd.Index(sorted(set(m1.index.normalize())))
    n_hol = max(1, int(len(days) / 365.25 * 8))
    hol = set(rng.choice(days, size=min(n_hol, len(days)), replace=False))
    is_hol = m1.index.normalize().isin(list(hol))
    keep = ~is_hol | (rng.random(len(m1)) < 0.15)
    m1 = m1[keep]

    root = Path(__file__).resolve().parents[1]
    outp = root / out_dir
    outp.mkdir(parents=True, exist_ok=True)
    frames = {"M1": m1}
    # MT5 convention: bar stamped at its OPEN time
    for tf, freq in [("M5", "5min"), ("M15", "15min"), ("M30", "30min"),
                     ("H1", "1h"), ("H4", "4h"), ("D1", "1D")]:
        agg = {"open": "first", "high": "max", "low": "min", "close": "last",
               "tick_volume": "sum", "spread": "mean"}
        agg = {k: v for k, v in agg.items() if k in m1.columns}
        frames[tf] = m1.resample(freq, label="left", closed="left").agg(agg).dropna(subset=["close"])
    for tf, df in frames.items():
        save_parquet(df, outp / f"XAUUSD_{tf}.parquet")
    # a small tick sample for cost model
    ticks = _synth_ticks(m1.tail(20000), seed)
    save_parquet(ticks, outp / "XAUUSD_ticks.parquet")
    return {tf: len(df) for tf, df in frames.items()}


def _synth_ticks(m1_tail, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for ts, row in m1_tail.iterrows():
        mid = row["close"]
        sp = 0.15 + 0.05 * rng.standard_normal()
        sp = max(sp, 0.08)
        rows.append((ts, mid - sp / 2, mid + sp / 2))
    df = pd.DataFrame(rows, columns=["time", "bid", "ask"]).set_index("time")
    df["spread_cents"] = (df["ask"] - df["bid"]) / 0.01
    return df


if __name__ == "__main__":
    print(build_all())
