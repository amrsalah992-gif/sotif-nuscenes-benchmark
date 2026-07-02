#!/usr/bin/env python3
"""Honest anomaly-detection baselines on the non-circular semantic task.

Positive class = clip contains a rare safety-critical road user/hazard
(nuScenes annotation-derived, independent of the detector's features).
One-class detectors train on NORMAL clips (no rare event) only.

Reports pooled (A) and scene-disjoint (B) AUC-ROC with bootstrap 95% CIs for
six classical detectors. Writes results/noncircular_summary.json.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data/processed/nuscenes_features_v2.csv"
OUT = PROJECT_ROOT / "results/noncircular_summary.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "velocity", "acceleration", "jerk", "yaw",
    "num_objects", "num_vehicles", "num_pedestrians",
    "min_distance_to_object", "time_of_day",
    "is_night", "has_rain", "has_jaywalker",
    "has_difficult_lighting", "has_construction", "high_pedestrian_activity",
]


def ocsvm(Xtr, Xte):
    return -OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(Xtr).score_samples(Xte)


def iforest(Xtr, Xte):
    return -IsolationForest(n_estimators=200, random_state=42).fit(Xtr).score_samples(Xte)


def lof(Xtr, Xte):
    return -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr).score_samples(Xte)


def pca_recon(Xtr, Xte):
    p = PCA(n_components=min(5, Xtr.shape[1])).fit(Xtr)
    return ((Xte - p.inverse_transform(p.transform(Xte))) ** 2).sum(1)


def mahalanobis(Xtr, Xte):
    c = EmpiricalCovariance().fit(Xtr)
    return c.mahalanobis(Xte)


def knn(Xtr, Xte):
    nn = NearestNeighbors(n_neighbors=min(5, len(Xtr))).fit(Xtr)
    return nn.kneighbors(Xte)[0].mean(1)


SCORERS = {
    "One-Class SVM": ocsvm, "Isolation Forest": iforest, "LOF": lof,
    "PCA reconstruction": pca_recon, "Mahalanobis": mahalanobis, "kNN distance": knn,
}


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, s)
    idx = np.arange(len(y))
    aucs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) == 2:
            aucs.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"auc": float(auc), "ci_low": float(lo), "ci_high": float(hi)}


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURE_COLUMNS].values.astype(float)
    y = df["rare_event"].values.astype(int)
    scenes = df["scene_token"].values
    normal = y == 0
    print(f"clips={len(df)}  positives={y.sum()} ({100*y.mean():.1f}%)  "
          f"normal-train={normal.sum()}")

    # Protocol A: pooled (train on all normal, score all)
    sc = StandardScaler().fit(X[normal])
    Xtr, Xall = sc.transform(X[normal]), sc.transform(X)
    pooled = {}
    for name, fn in SCORERS.items():
        pooled[name] = boot_ci(y, fn(Xtr, Xall))
        print(f"[A] {name:20s} {pooled[name]['auc']:.3f}")

    # Protocol B: scene-disjoint grouped CV
    gkf = GroupKFold(n_splits=10)
    oof = {name: np.full(len(df), np.nan) for name in SCORERS}
    for tr, te in gkf.split(X, y, groups=scenes):
        ntr = tr[y[tr] == 0]
        if len(ntr) < 50:
            continue
        s = StandardScaler().fit(X[ntr])
        Xr, Xe = s.transform(X[ntr]), s.transform(X[te])
        for name, fn in SCORERS.items():
            oof[name][te] = fn(Xr, Xe)
    disjoint = {}
    for name, s in oof.items():
        v = ~np.isnan(s)
        disjoint[name] = boot_ci(y[v], s[v])
        print(f"[B] {name:20s} {disjoint[name]['auc']:.3f}")

    OUT.write_text(json.dumps({
        "task": "rare safety-critical road user/hazard detection (non-circular)",
        "n_clips": int(len(df)), "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "protocol_a_pooled": pooled,
        "protocol_b_scene_disjoint": disjoint,
    }, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
