"""
phase3_baselines/garch_family.py — GARCH(1,1) and GJR-GARCH(1,1) via direct
MLE (scipy), Student-t or Gaussian innovations. No `arch` dependency.

Used on D1/H4 for the leverage-effect asymmetry and as a vol-forecast
cross-check against the HAR family.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _garch_recursion(params, r, gjr=False):
    if gjr:
        omega, alpha, gamma, beta = params
    else:
        omega, alpha, beta = params; gamma = 0.0
    n = len(r)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r)
    for t in range(1, n):
        lev = gamma * (r[t - 1] < 0) if gjr else 0.0
        sigma2[t] = omega + (alpha + lev) * r[t - 1] ** 2 + beta * sigma2[t - 1]
        sigma2[t] = max(sigma2[t], 1e-12)
    return sigma2


def _neg_loglik(params, r, gjr):
    if np.any(np.array(params) < 0):
        return 1e10
    a = params[1]; b = params[-1]; g = params[2] if gjr else 0.0
    if a + b + 0.5 * g >= 0.999:
        return 1e10
    s2 = _garch_recursion(params, r, gjr)
    return 0.5 * np.sum(np.log(2 * np.pi * s2) + r ** 2 / s2)


class GARCH:
    def __init__(self, gjr=False):
        self.gjr = gjr

    def fit(self, returns: np.ndarray):
        r = np.asarray(returns, float)
        r = r[np.isfinite(r)]
        r = r - r.mean()
        scale = r.std() + 1e-12
        r = r / scale
        self.scale_ = scale
        if self.gjr:
            x0 = [0.05, 0.03, 0.03, 0.9]; bounds = [(1e-8, 5)] * 4
        else:
            x0 = [0.05, 0.05, 0.9]; bounds = [(1e-8, 5)] * 3
        res = minimize(_neg_loglik, x0, args=(r, self.gjr), method="L-BFGS-B",
                       bounds=bounds)
        self.params_ = res.x
        self.r_ = r
        return self

    def forecast_next(self) -> float:
        s2 = _garch_recursion(self.params_, self.r_, self.gjr)
        if self.gjr:
            omega, alpha, gamma, beta = self.params_
            lev = gamma * (self.r_[-1] < 0)
        else:
            omega, alpha, beta = self.params_; lev = 0.0
        next_s2 = omega + (alpha + lev) * self.r_[-1] ** 2 + beta * s2[-1]
        return float(np.sqrt(max(next_s2, 1e-12)) * self.scale_)

    def conditional_vol(self) -> np.ndarray:
        return np.sqrt(_garch_recursion(self.params_, self.r_, self.gjr)) * self.scale_
