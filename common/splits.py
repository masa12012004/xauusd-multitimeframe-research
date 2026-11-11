"""
common/splits.py — chronological train / test / validation segmentation.

Three CONTIGUOUS, time-ordered segments with an embargo between them:

    |<---- train 50% ---->|xx|<-- test 30% -->|xx|<- validation 20% ->|

  train      : parameters may be fitted here (and only here)
  test       : model / threshold selection is scored here
  validation : untouched final holdout — the number that decides deployment

The embargo (`embargo_bars`) is dropped at each boundary so a label whose
horizon straddles the split cannot leak information from one segment into the
next. Without it a triple-barrier label opened near the end of `train` can
resolve inside `test`, which quietly contaminates the very segment you are
using to judge the model.

Each segment is backtested from the SAME initial capital, so results are
directly comparable and a strong early period cannot flatter later ones
through compounding.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Segment:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    n_bars: int

    def mask(self, index: pd.DatetimeIndex):
        return (index >= self.start) & (index <= self.end)

    def slice(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[self.start:self.end]

    def to_dict(self) -> dict:
        return {"name": self.name, "start": str(self.start), "end": str(self.end),
                "n_bars": int(self.n_bars)}


def make_splits(index: pd.DatetimeIndex, fracs: dict | None = None,
                embargo_bars: int = 0) -> list[Segment]:
    """Contiguous chronological segments with an embargo gap between them."""
    fracs = fracs or {"train": 0.5, "test": 0.3, "validation": 0.2}
    index = pd.DatetimeIndex(index).sort_values()
    n = len(index)
    if n < 10:
        return [Segment("all", index[0], index[-1], n)]

    total = sum(fracs.values())
    order = ["train", "test", "validation"]
    order = [k for k in order if k in fracs] + [k for k in fracs if k not in order]

    # Reserve the embargo gaps FIRST, then split the remainder by the
    # configured proportions. Allocating full nominal widths and then inserting
    # gaps silently shrinks the LAST segment — which is validation, the one
    # window we least want to quietly shorten.
    n_gaps = max(0, len(order) - 1)
    usable = max(10, n - embargo_bars * n_gaps)

    segs, cursor = [], 0
    for i, name in enumerate(order):
        width = int(round(usable * fracs[name] / total))
        lo = cursor
        hi = (n - 1) if i == len(order) - 1 else min(n - 1, lo + width - 1)
        if lo > hi:
            continue
        segs.append(Segment(name, index[lo], index[hi], hi - lo + 1))
        cursor = hi + 1 + embargo_bars       # embargo gap before next segment
        if cursor >= n:
            break
    return segs


def split_report(segs: list[Segment]) -> list[dict]:
    return [s.to_dict() for s in segs]
