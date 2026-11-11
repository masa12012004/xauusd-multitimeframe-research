"""
phase2_regime/hmm_regime.py — self-contained Gaussian HMM (diagonal covariance)
with Baum-Welch training and a FILTERED (causal) posterior for live use.

No hmmlearn dependency. States typically resolve to: low-vol drift, trending,
high-vol stress, chop. Fit on D1/H4 observation vector
[fracdiff_return, log-RV, RV-ratio, skew].

§0.6: this is a PhaseComponent — fit(train) only; transform() runs the causal
forward filter over any data using the trained params.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.utils import PhaseComponent


def _gauss_logpdf(X, mean, var):
    var = np.clip(var, 1e-8, None)
    return -0.5 * (np.log(2 * np.pi * var) + (X - mean) ** 2 / var).sum(axis=1)


class GaussianHMM(PhaseComponent):
    def __init__(self, n_states=4, n_iter=50, tol=1e-3, seed=0):
        super().__init__()
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.seed = seed

    # ---------- training (Baum-Welch) ----------
    def fit(self, X: pd.DataFrame, data_up_to=None):
        if data_up_to is not None:
            X = X[X.index <= data_up_to]
        self.cols_ = list(X.columns)
        obs = np.nan_to_num(X.values.astype(float))
        n, d = obs.shape
        rng = np.random.default_rng(self.seed)
        K = self.n_states
        # init via quantile buckets on first column (vol)
        order = np.argsort(obs[:, min(1, d - 1)])
        means = np.array([obs[order[int((k + 0.5) / K * n)]] for k in range(K)])
        var = np.tile(obs.var(axis=0) + 1e-6, (K, 1))
        A = np.full((K, K), 1.0 / K)
        pi = np.full(K, 1.0 / K)

        prev_ll = -np.inf
        for _ in range(self.n_iter):
            logB = np.column_stack([_gauss_logpdf(obs, means[k], var[k]) for k in range(K)])
            alpha, c = self._forward(logB, A, pi)
            beta = self._backward(logB, A, c)
            ll = -np.log(c).sum()
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-12
            xi_sum = self._xi_sum(logB, A, alpha, beta, c)
            # M-step
            pi = gamma[0] + 1e-12; pi /= pi.sum()
            A = xi_sum / (xi_sum.sum(axis=1, keepdims=True) + 1e-12)
            for k in range(K):
                w = gamma[:, k][:, None]
                sw = w.sum() + 1e-12
                means[k] = (w * obs).sum(axis=0) / sw
                var[k] = (w * (obs - means[k]) ** 2).sum(axis=0) / sw + 1e-6
            if abs(ll - prev_ll) < self.tol * (abs(prev_ll) + 1):
                break
            prev_ll = ll

        # order states by log-RV mean (col 1) => interpretable ordering
        vol_col = min(1, d - 1)
        order = np.argsort(means[:, vol_col])
        self.means_ = means[order]; self.var_ = var[order]
        self.A_ = A[np.ix_(order, order)]; self.pi_ = pi[order]
        self.pi_ /= self.pi_.sum()
        self._train_window = (X.index.min(), X.index.max())
        self._params = {"n_states": K, "means": self.means_.round(5).tolist()}
        self._fitted = True
        return self

    def _forward(self, logB, A, pi):
        n, K = logB.shape
        alpha = np.zeros((n, K)); c = np.zeros(n)
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        a = pi * B[0]; c[0] = a.sum() + 1e-300; alpha[0] = a / c[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum() + 1e-300
            alpha[t] = a / c[t]
        return alpha, c

    def _backward(self, logB, A, c):
        n, K = logB.shape
        beta = np.zeros((n, K)); beta[-1] = 1.0
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        for t in range(n - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        return beta

    def _xi_sum(self, logB, A, alpha, beta, c):
        n, K = logB.shape
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        xi = np.zeros((K, K))
        for t in range(n - 1):
            m = (alpha[t][:, None] * A) * (B[t + 1] * beta[t + 1])[None, :]
            xi += m / (c[t + 1])
        return xi + 1e-12

    # ---------- FILTERED (causal) posterior for live/transform ----------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        obs = np.nan_to_num(X[self.cols_].values.astype(float))
        n, K = len(obs), self.n_states
        logB = np.column_stack([_gauss_logpdf(obs, self.means_[k], self.var_[k])
                                for k in range(K)])
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        alpha = np.zeros((n, K))
        a = self.pi_ * B[0]; alpha[0] = a / (a.sum() + 1e-300)
        for t in range(1, n):
            a = (alpha[t - 1] @ self.A_) * B[t]
            alpha[t] = a / (a.sum() + 1e-300)   # filtered posterior, no lookahead
        cols = [f"hmm_p{k}" for k in range(K)]
        out = pd.DataFrame(alpha, index=X.index, columns=cols)
        out["hmm_state"] = alpha.argmax(axis=1)
        return out
