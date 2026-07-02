#!/usr/bin/env python3
"""Two diagnostics that explain the near-chance rare-event detection result.

(1) Domain-shift detection (Boston -> Singapore): one-class detectors trained on
    Boston NORMAL clips, asked to flag Singapore clips vs held-out Boston clips.
    High AUC here shows the SAME features DO carry strong, transferable signal --
    just about operating domain, not rare-event presence.

(2) Supervised topline: label-supervised classifiers (logistic regression,
    random forest, gradient boosting) for rare_event under scene-disjoint
    GroupKFold. Establishes the achievable ceiling with the given features, so
    the one-class near-chance result can be attributed to representation limits
    rather than to the one-class framing alone.

Writes results/domainshift_summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data/processed/nuscenes_features_v3.csv"
OUT = PROJECT_ROOT / "results/domainshift_summary.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)

BASE = ["velocity", "acceleration", "jerk", "yaw", "num_objects", "num_vehicles",
        "num_pedestrians", "min_distance_to_object", "time_of_day", "is_night",
        "has_rain", "has_jaywalker", "has_difficult_lighting", "has_construction",
        "high_pedestrian_activity"]
RICH = ["n_ann", "obj_range_min", "obj_range_mean", "obj_range_std",
        "obj_frac_within_10m", "obj_frac_within_20m", "obj_area_mean",
        "obj_area_std", "obj_lidarpts_mean", "obj_frac_moving", "obj_bearing_std"]
FEATURES = BASE + RICH


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, s)
    idx = np.arange(len(y))
    aucs = [roc_auc_score(y[b], s[b]) for b in
            (rng.choice(idx, len(idx), replace=True) for _ in range(n))
            if len(np.unique(y[b])) == 2]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"auc": float(auc), "ci_low": float(lo), "ci_high": float(hi)}


def domain_shift(df):
    """Train on Boston normal; detect Singapore vs held-out Boston (label=Singapore)."""
    X = df[FEATURES].values.astype(float)
    boston = df["is_boston"].values == 1
    normal = df["rare_event"].values == 0
    # held-out Boston test = 30% of Boston clips
    b_idx = np.where(boston)[0]
    RNG.shuffle(b_idx)
    n_test = len(b_idx) // 3
    b_test, b_train = b_idx[:n_test], b_idx[n_test:]
    b_train = b_train[normal[b_train]]  # train on normal Boston only
    s_idx = np.where(~boston)[0]
    test_idx = np.concatenate([b_test, s_idx])
    y = np.concatenate([np.zeros(len(b_test)), np.ones(len(s_idx))]).astype(int)

    sc = StandardScaler().fit(X[b_train])
    Xtr = sc.transform(X[b_train])
    if len(Xtr) > 8000:
        Xtr = Xtr[RNG.choice(len(Xtr), 8000, replace=False)]
    Xte = sc.transform(X[test_idx])
    out = {}
    out["One-Class SVM"] = boot_ci(y, -OneClassSVM(nu=0.1, gamma="scale").fit(Xtr).score_samples(Xte))
    out["Isolation Forest"] = boot_ci(y, -IsolationForest(n_estimators=200, random_state=42).fit(Xtr).score_samples(Xte))
    nn = NearestNeighbors(n_neighbors=5).fit(Xtr)
    out["kNN distance"] = boot_ci(y, nn.kneighbors(Xte)[0].mean(1))
    return {"n_boston_test": int(len(b_test)), "n_singapore": int(len(s_idx)), "auc": out}


def supervised_topline(df):
    """Scene-disjoint supervised ceiling for rare_event."""
    X = df[FEATURES].values.astype(float)
    y = df["rare_event"].values.astype(int)
    scenes = df["scene_token"].values
    models = {
        "Logistic regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random forest": lambda: RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1),
        "Gradient boosting": lambda: GradientBoostingClassifier(random_state=42),
    }
    gkf = GroupKFold(n_splits=10)
    oof = {m: np.full(len(df), np.nan) for m in models}
    for tr, te in gkf.split(X, y, groups=scenes):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        for m, ctor in models.items():
            clf = ctor().fit(Xtr, y[tr])
            oof[m][te] = clf.predict_proba(Xte)[:, 1]
    return {m: boot_ci(y, s) for m, s in oof.items()}


def main():
    df = pd.read_csv(DATA).fillna(0.0)
    ds = domain_shift(df)
    print("=== domain shift (Boston->Singapore) ===")
    for k, v in ds["auc"].items():
        print(f"  {k:20s} {v['auc']:.3f}")
    sup = supervised_topline(df)
    print("=== supervised topline (scene-disjoint) ===")
    for k, v in sup.items():
        print(f"  {k:20s} {v['auc']:.3f}")
    OUT.write_text(json.dumps({"domain_shift": ds, "supervised_topline": sup}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
