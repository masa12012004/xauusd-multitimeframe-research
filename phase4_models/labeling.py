"""
phase4_models/labeling.py — triple-barrier labeling with volatility-scaled
barriers (López de Prado), CUSUM event sampling, uniqueness sample weights,
and meta-labeling.

Barriers use the Phase 3 FORECAST vol (not trailing) so labels don't lag
regime shifts. Vertical barrier = horizon h. Event sampling on CUSUM events
avoids the ~50x redundant-sample inflation of bar-by-bar labeling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(close: pd.Series, events: pd.DatetimeIndex,
                          sigma: pd.Series, h: int, k_u: float, k_l: float,
                          side: pd.Series | None = None) -> pd.DataFrame:
    """For each event time, find which barrier is hit first within h bars.
    Returns label in {-1,0,1}, the touch time t1, and realized return.
    If `side` given (primary direction), labels become META (1 if the sided
    trade would have hit its profit barrier, else 0)."""
    close = close.sort_index()
    idx = close.index
    pos_of = {t: i for i, t in enumerate(idx)}
    rows = []
    for t in events:
        if t not in pos_of:
            continue
        i0 = pos_of[t]
        if i0 + h >= len(idx):
            continue
        p0 = close.iloc[i0]
        s = sigma.get(t, np.nan)
        if not np.isfinite(s) or s <= 0:
            continue
        up = p0 * np.exp(k_u * s * np.sqrt(h))
        dn = p0 * np.exp(-k_l * s * np.sqrt(h))
        path = close.iloc[i0 + 1:i0 + 1 + h]
        hit_up = path[path >= up]
        hit_dn = path[path <= dn]
        t_up = hit_up.index[0] if len(hit_up) else None
        t_dn = hit_dn.index[0] if len(hit_dn) else None
        if t_up and t_dn:
            first, lab = (t_up, 1) if t_up <= t_dn else (t_dn, -1)
        elif t_up:
            first, lab = t_up, 1
        elif t_dn:
            first, lab = t_dn, -1
        else:
            first, lab = path.index[-1], 0
        ret = np.log(close.loc[first] / p0)
        row = {"event": t, "t1": first, "ret": ret, "bin": lab}
        if side is not None:
            sd = side.get(t, 0)
            row["side"] = sd
            # meta-label: did the sided trade reach profit?
            row["meta"] = int((sd > 0 and lab == 1) or (sd < 0 and lab == -1))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["event", "t1", "ret", "bin"])
    return pd.DataFrame(rows).set_index("event")


def cusum_events(series: pd.Series, threshold_sigma: float = 1.0) -> pd.DatetimeIndex:
    from phase2_regime.changepoint import cusum_filter
    return cusum_filter(series, threshold_sigma)


def uniqueness_weights(t1: pd.Series, close_index: pd.DatetimeIndex) -> pd.Series:
    """Average label uniqueness (concurrency-adjusted) per event."""
    t1 = t1.dropna().sort_index()
    idx = close_index
    conc = pd.Series(0.0, index=idx)
    for t0, t1v in t1.items():
        conc.loc[t0:t1v] += 1.0
    w = {}
    for t0, t1v in t1.items():
        seg = conc.loc[t0:t1v]
        w[t0] = float((1.0 / seg.replace(0, np.nan)).mean())
    s = pd.Series(w)
    return (s / s.mean()).clip(upper=5.0)
