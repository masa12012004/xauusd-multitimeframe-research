"""
phase4_models/gbm_model.py — L3 gradient-boosted trees, the workhorse.

Uses LightGBM if available, else falls back to sklearn HistGradientBoosting
(same gate applies to both). Monotonic constraints where economically justified
can be passed in. Trained with sample (uniqueness) weights.
"""
from __future__ import annotations

import numpy as np

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
from sklearn.ensemble import HistGradientBoostingClassifier


class GBMClassifier:
    def __init__(self, params: dict | None = None, seed: int = 0):
        self.seed = seed
        self.params = params or {}
        self.model = None
        self.backend = "lightgbm" if HAS_LGB else "sklearn-hgb"

    def fit(self, X, y, sample_weight=None):
        if HAS_LGB:
            p = {"objective": "binary", "num_leaves": 31, "max_depth": 5,
                 "learning_rate": 0.03, "n_estimators": 300,
                 "subsample": 0.8, "colsample_bytree": 0.8,
                 "reg_lambda": 1.0, "deterministic": True, "force_row_wise": True,
                 "seed": self.seed, "verbose": -1}
            p.update(self.params)
            self.model = lgb.LGBMClassifier(**p)
            self.model.fit(X, y, sample_weight=sample_weight)
        else:
            self.model = HistGradientBoostingClassifier(
                max_depth=5, learning_rate=0.05, max_iter=300,
                l2_regularization=1.0, random_state=self.seed,
                early_stopping=False)
            self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, names):
        if HAS_LGB:
            imp = self.model.feature_importances_
        else:
            # HGB has no native importances -> permutation would be needed;
            # return zeros as a placeholder (SHAP computed separately if desired)
            imp = np.zeros(len(names))
        return dict(zip(names, imp.tolist()))
