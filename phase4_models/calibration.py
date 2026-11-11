"""
phase4_models/calibration.py — probability calibration (isotonic/Platt),
Expected Calibration Error, and split-conformal prediction for distribution-
free coverage. Calibration is fit on OOS folds only.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def fit_isotonic(p_oos, y_oos):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_oos, y_oos)
    return iso


def platt(p_oos, y_oos):
    lr = LogisticRegression()
    lr.fit(p_oos.reshape(-1, 1), y_oos)
    return lambda p: lr.predict_proba(p.reshape(-1, 1))[:, 1]


def expected_calibration_error(p, y, n_bins=10):
    p = np.asarray(p); y = np.asarray(y)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1])
        if m.sum() == 0:
            continue
        conf = p[m].mean(); acc = y[m].mean()
        ece += (m.sum() / len(p)) * abs(acc - conf)
    return float(ece)


def split_conformal_interval(residuals, alpha=0.1):
    """Return the (1-alpha) absolute-residual quantile for a symmetric interval."""
    r = np.abs(np.asarray(residuals))
    q = np.quantile(r, 1 - alpha)
    return float(q)
