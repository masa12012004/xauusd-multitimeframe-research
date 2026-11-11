"""
phase1_features/signature.py — truncated path signatures (depth 2-3) over
normalized OHLC paths. Gated: computed only for M5/M15 and kept only if they
add incremental value over the base set (checked in Phase 4 feature selection).

Pure-numpy signature (no `iisignature` dependency) up to depth 3, over the
2-D path (time-normalized, close). Expensive → windowed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _signature_depth3(path: np.ndarray) -> np.ndarray:
    """path: (L, d) increments integrated. Returns level-1..3 signature terms
    for d=2 (11 terms). Lightweight iterated-integral computation."""
    d = path.shape[1]
    diffs = np.diff(path, axis=0)
    # level 1
    S1 = diffs.sum(axis=0)  # (d,)
    # level 2
    S2 = np.zeros((d, d))
    running = np.zeros(d)
    for k in range(len(diffs)):
        S2 += np.outer(running, diffs[k]) + 0.5 * np.outer(diffs[k], diffs[k])
        running += diffs[k]
    # level 3 (diagonal-ish summary to keep it cheap)
    S3 = np.zeros(d)
    running = np.zeros(d)
    for k in range(len(diffs)):
        S3 += running ** 2 * diffs[k]
        running += diffs[k]
    return np.concatenate([S1, S2.flatten(), S3])


def signature_features(df: pd.DataFrame, window=30, step=1) -> pd.DataFrame:
    c = df["close"].values.astype(float)
    t = np.linspace(0, 1, len(c))
    n_terms = 2 + 4 + 2
    cols = [f"sig_{i}" for i in range(n_terms)]
    out = np.full((len(c), n_terms), np.nan)
    for i in range(window, len(c)):
        seg_c = c[i - window:i]
        seg_c = (seg_c - seg_c.mean()) / (seg_c.std() + 1e-9)
        seg_t = t[i - window:i]
        path = np.column_stack([seg_t - seg_t[0], seg_c])
        out[i] = _signature_depth3(path)
    return pd.DataFrame(out, index=df.index, columns=cols)
