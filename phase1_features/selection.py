"""
phase1_features/selection.py — correlation-cluster pruning, MDA importance
(purged), and mutual-information screening. Targets 40-80 features per TF.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import log_loss


def correlation_clusters(X: pd.DataFrame, max_corr=0.95) -> list[list[str]]:
    corr = X.corr().abs().fillna(0)
    dist = (1 - corr).to_numpy(copy=True)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2  # enforce symmetry for squareform
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=1 - max_corr, criterion="distance")
    clusters = {}
    for col, lab in zip(X.columns, labels):
        clusters.setdefault(lab, []).append(col)
    return list(clusters.values())


def pick_cluster_representatives(X: pd.DataFrame, y: pd.Series,
                                 clusters: list[list[str]]) -> list[str]:
    mi = pd.Series(mutual_info_classif(X.fillna(0), y, random_state=0),
                   index=X.columns)
    reps = []
    for cl in clusters:
        reps.append(mi[cl].idxmax())
    return reps


def mda_importance(X: pd.DataFrame, y: pd.Series, n_splits=5, seed=0) -> pd.Series:
    """Mean-decrease-accuracy with simple time-ordered CV (purge handled by caller)."""
    from sklearn.model_selection import TimeSeriesSplit
    tss = TimeSeriesSplit(n_splits=n_splits)
    Xf = X.fillna(0).values
    yv = y.values
    imp = pd.DataFrame(columns=X.columns)
    rng = np.random.default_rng(seed)
    for i, (tr, te) in enumerate(tss.split(Xf)):
        if len(np.unique(yv[tr])) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=100, max_depth=5,
                                     n_jobs=-1, random_state=seed)
        clf.fit(Xf[tr], yv[tr])
        p = clf.predict_proba(Xf[te])
        base = -log_loss(yv[te], p, labels=clf.classes_)
        for j, col in enumerate(X.columns):
            Xp = Xf[te].copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pp = clf.predict_proba(Xp)
            imp.loc[i, col] = base - (-log_loss(yv[te], pp, labels=clf.classes_))
    return imp.mean().astype(float).sort_values(ascending=False)


def select_features(X: pd.DataFrame, y: pd.Series, max_corr=0.95,
                    target_max=80, max_rows=60000) -> tuple[list[str], dict]:
    """Feature SELECTION only (not fitting the final model), so an evenly-spaced
    subsample is statistically sufficient and keeps M5/M1-scale runs tractable.
    Even striding preserves the time ordering the purged CV inside MDA needs."""
    X = X.dropna(axis=1, how="all")
    m = y.notna()
    X, y = X.loc[m], y.loc[m]
    valid = X.columns[X.notna().mean() > 0.5]
    X = X[valid]
    if len(X) > max_rows:
        step = int(np.ceil(len(X) / max_rows))
        X, y = X.iloc[::step], y.iloc[::step]
    clusters = correlation_clusters(X, max_corr)
    reps = pick_cluster_representatives(X, y, clusters)
    imp = mda_importance(X[reps], y)
    chosen = imp.head(target_max).index.tolist()
    info = {"n_input": int(X.shape[1]), "n_clusters": len(clusters),
            "n_selected": len(chosen),
            "importance": {k: round(float(v), 5) for k, v in imp.items()}}
    return chosen, info
