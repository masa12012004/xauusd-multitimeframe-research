"""
phase3_baselines/har_rv.py — HAR-RV family volatility forecasters (Corsi 2009),
with the HAR-J (jump) and HARQ (quarticity) extensions.

TWO DESIGN POINTS THAT MATTER NUMERICALLY (both learned from real gold data):

1. **Fitted in LOG space.** Level-space OLS can and does emit forecasts <= 0.
   QLIKE = mean(a/f - log(a/f) - 1) divides by the forecast, so a single zero
   forecast sends the loss to ~1e7 and makes the whole comparison meaningless.
   Estimating log(RV) and exponentiating guarantees a strictly positive
   forecast by construction. (Log-HAR is standard practice, not a workaround.)

2. **Non-overlapping target.** Forecasting `rv.shift(-1)` from a trailing
   w-bar RV shares w-1 of w bars between predictor and target, so the
   random-walk benchmark is near-unbeatable (corr ~0.84) and HAR looks
   worthless even when it is not. The honest problem is: given information at
   t, forecast realized vol over the NEXT w bars.

Real gold has runs of identical closes (thin/holiday sessions), so RV is
genuinely 0 for some windows. Zero measured vol is an artifact of no trading,
not true zero volatility, so RV is floored at a training-set percentile.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.utils import PhaseComponent


def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def build_rv_and_target(ret: pd.Series, w: int) -> tuple[pd.Series, pd.Series]:
    """rv_t = realized vol over the trailing w bars (known at t).
    target_t = realized vol over the NEXT w bars (non-overlapping with rv_t)."""
    rv = np.sqrt((ret ** 2).rolling(w).sum())
    target = rv.shift(-w)
    return rv, target


def rv_floor(rv: pd.Series, q: float = 0.01) -> float:
    """Positive floor from the TRAINING sample only (§0.6). Zero-RV windows
    are a measurement artifact of flat quotes, not true zero volatility."""
    pos = rv[(rv > 0) & np.isfinite(rv)]
    if pos.empty:
        return 1e-8
    return float(max(pos.quantile(q), 1e-10))


def har_design(rv: pd.Series, floor: float, jump: pd.Series | None = None,
               rq: pd.Series | None = None) -> pd.DataFrame:
    """HAR design in LOG space: daily / weekly / monthly log-RV components."""
    r = rv.clip(lower=floor)
    lr = np.log(r)
    X = pd.DataFrame({
        "const": 1.0,
        "lrv_d": lr,
        "lrv_w": lr.rolling(5).mean(),
        "lrv_m": lr.rolling(22).mean(),
    }, index=rv.index)
    if jump is not None:
        # bounded jump share of variance in [0,1] -> safe in log-space regression
        share = (jump / (r ** 2 + 1e-18)).clip(0.0, 1.0)
        X["jump_share"] = share.fillna(0.0)
    if rq is not None:
        # HARQ: let the daily coefficient vary with (standardised) quarticity
        z = np.sqrt(rq.clip(lower=0)) / (r ** 2 + 1e-18)
        z = ((z - z.rolling(250, min_periods=20).mean())
             / (z.rolling(250, min_periods=20).std() + 1e-12)).clip(-3, 3)
        X["harq"] = (lr * z).fillna(0.0)
    return X.replace([np.inf, -np.inf], np.nan)


class HARModel(PhaseComponent):
    """Log-space HAR-(J)(Q). fit() uses only data up to `data_up_to`."""

    def __init__(self, use_jump=True, use_harq=True):
        super().__init__()
        self.use_jump = use_jump
        self.use_harq = use_harq
        self.floor_ = None

    def fit(self, rv: pd.Series, target: pd.Series, jump=None, rq=None,
            data_up_to=None):
        train_rv = rv if data_up_to is None else rv[rv.index <= data_up_to]
        self.floor_ = rv_floor(train_rv)
        X = har_design(rv, self.floor_, jump if self.use_jump else None,
                       rq if self.use_harq else None)
        y = np.log(target.clip(lower=self.floor_))
        data = X.join(y.rename("target")).replace([np.inf, -np.inf], np.nan).dropna()
        if data_up_to is not None:
            data = data[data.index <= data_up_to]
        self.cols_ = list(X.columns)
        if len(data) < 50:
            raise ValueError(f"HAR: only {len(data)} usable training rows")
        self.beta_ = _ols(data[self.cols_].values, data["target"].values)
        # Duan's smearing estimator: E[RV] = exp(Xb) * E[exp(residual)].
        # Without it, exp() of a log-space fit systematically under-predicts
        # the level (Jensen), which shows up as a Mincer-Zarnowitz slope > 1.
        resid = data["target"].values - data[self.cols_].values @ self.beta_
        self.smear_ = float(np.mean(np.exp(np.clip(resid, -50, 50))))
        self._train_window = (data.index.min(), data.index.max())
        self._params = {"beta": self.beta_.round(6).tolist(), "cols": self.cols_,
                        "floor": self.floor_, "smearing": round(self.smear_, 6)}
        self._fitted = True
        return self

    def predict(self, rv: pd.Series, jump=None, rq=None) -> pd.Series:
        X = har_design(rv, self.floor_, jump if self.use_jump else None,
                       rq if self.use_harq else None)[self.cols_]
        Xv = np.nan_to_num(X.values, nan=0.0, posinf=0.0, neginf=0.0)
        # exp() of the log-forecast -> STRICTLY POSITIVE by construction,
        # times the smearing factor to undo the log-retransformation bias.
        pred = np.exp(np.clip(Xv @ self.beta_, -50, 50)) * getattr(self, "smear_", 1.0)
        return pd.Series(pred, index=rv.index).clip(lower=self.floor_)


# --------------------------------------------------------------------------
# Loss functions (robust: both actual and forecast must be strictly positive)
# --------------------------------------------------------------------------
def _valid_pairs(actual, forecast, floor=0.0):
    a = np.asarray(actual, float)
    f = np.asarray(forecast, float)
    m = (np.isfinite(a) & np.isfinite(f) & (a > floor) & (f > floor))
    return a[m], f[m], int(m.sum())


def qlike(actual, forecast, floor: float = 0.0) -> float:
    """QLIKE loss. Undefined where actual or forecast is non-positive, so those
    observations are EXCLUDED rather than silently clipped — clipping to 1e-12
    is what produced 1e7 'losses' on real data."""
    a, f, n = _valid_pairs(actual, forecast, floor)
    if n < 20:
        return float("nan")
    r = a / f
    return float(np.mean(r - np.log(r) - 1))


def mse(actual, forecast, floor: float = 0.0) -> float:
    a, f, n = _valid_pairs(actual, forecast, floor)
    if n < 20:
        return float("nan")
    return float(np.mean((a - f) ** 2))


def mincer_zarnowitz(actual, forecast, floor: float = 0.0):
    """Regress actual on [1, forecast]; slope ~1 and intercept ~0 if unbiased."""
    a, f, n = _valid_pairs(actual, forecast, floor)
    if n < 20:
        return {"intercept": float("nan"), "slope": float("nan"), "n": n}
    X = np.column_stack([np.ones(n), f])
    beta = _ols(X, a)
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "n": n}
