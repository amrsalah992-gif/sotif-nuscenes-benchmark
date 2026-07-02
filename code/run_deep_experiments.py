#!/usr/bin/env python3
"""Deep + classical anomaly detectors on the richer, category-agnostic features.

Detectors train on NORMAL clips (no rare event) only; positive class = rare
safety-critical road user/hazard (non-circular semantic label).

Deep baselines (scikit-learn, CPU; torch unavailable in this environment):
  * Autoencoder      - MLP reconstruction error.
  * Deep SVDD (surrogate) - distance to the normal-data centroid in the AE
                       bottleneck latent (standard deep one-class scoring).
  * GMM              - negative log-likelihood under a Gaussian mixture fit to
                       normal data (density baseline).

Also re-runs the classical detectors on the richer features for a fair table.
Pooled (A) and scene-disjoint (B) AUC-ROC with bootstrap 95% CIs.
Writes results/deep_summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data/processed/nuscenes_features_v3.csv"
OUT = PROJECT_ROOT / "results/deep_summary.json"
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

MAX_OC = 8000  # subsample cap for O(n^2) detectors (OCSVM/LOF)


def _sub(X):
    if len(X) > MAX_OC:
        return X[RNG.choice(len(X), MAX_OC, replace=False)]
    return X


def ocsvm(Xtr, Xte):
    return -OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(_sub(Xtr)).score_samples(Xte)


def iforest(Xtr, Xte):
    return -IsolationForest(n_estimators=200, random_state=42).fit(Xtr).score_samples(Xte)


def lof(Xtr, Xte):
    return -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(_sub(Xtr)).score_samples(Xte)


def pca_recon(Xtr, Xte):
    p = PCA(n_components=min(8, Xtr.shape[1])).fit(Xtr)
    return ((Xte - p.inverse_transform(p.transform(Xte))) ** 2).sum(1)


def mahalanobis(Xtr, Xte):
    return EmpiricalCovariance().fit(Xtr).mahalanobis(Xte)


def knn(Xtr, Xte):
    nn = NearestNeighbors(n_neighbors=5).fit(_sub(Xtr))
    return nn.kneighbors(Xte)[0].mean(1)


def gmm(Xtr, Xte):
    g = GaussianMixture(n_components=5, covariance_type="full", random_state=42,
                        reg_covar=1e-4).fit(Xtr)
    return -g.score_samples(Xte)


def _fit_ae(Xtr):
    return MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu",
                        max_iter=150, early_stopping=True, random_state=42).fit(Xtr, Xtr)


def _latent(ae, X):
    """Forward-propagate to the bottleneck (2nd hidden layer) activations."""
    a = X
    for i in range(2):  # input->32, 32->8
        a = np.maximum(a @ ae.coefs_[i] + ae.intercepts_[i], 0.0)
    return a


def ae_and_svdd(Xtr, Xte):
    ae = _fit_ae(Xtr)
    recon = ((Xte - ae.predict(Xte)) ** 2).sum(1)
    center = _latent(ae, Xtr).mean(0)
    svdd = ((_latent(ae, Xte) - center) ** 2).sum(1)
    return recon, svdd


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


SIMPLE = {"One-Class SVM": ocsvm, "Isolation Forest": iforest, "LOF": lof,
          "PCA reconstruction": pca_recon, "Mahalanobis": mahalanobis,
          "kNN distance": knn, "GMM": gmm}


def score_all(Xtr, Xte):
    out = {name: fn(Xtr, Xte) for name, fn in SIMPLE.items()}
    recon, svdd = ae_and_svdd(Xtr, Xte)
    out["Autoencoder"] = recon
    out["Deep SVDD"] = svdd
    return out


def main():
    df = pd.read_csv(DATA).fillna(0.0)
    X = df[FEATURES].values.astype(float)
    y = df["rare_event"].values.astype(int)
    scenes = df["scene_token"].values
    normal = y == 0
    print(f"clips={len(df)} pos={y.sum()} ({100*y.mean():.1f}%) features={len(FEATURES)}")

    # Protocol A: pooled
    sc = StandardScaler().fit(X[normal])
    A = score_all(sc.transform(X[normal]), sc.transform(X))
    pooled = {}
    for name, s in A.items():
        pooled[name] = boot_ci(y, s)
        print(f"[A] {name:20s} {pooled[name]['auc']:.3f}")

    # Protocol B: scene-disjoint grouped CV
    gkf = GroupKFold(n_splits=10)
    names = list(A.keys())
    oof = {name: np.full(len(df), np.nan) for name in names}
    for k, (tr, te) in enumerate(gkf.split(X, y, groups=scenes)):
        ntr = tr[y[tr] == 0]
        if len(ntr) < 50:
            continue
        s = StandardScaler().fit(X[ntr])
        sc_out = score_all(s.transform(X[ntr]), s.transform(X[te]))
        for name in names:
            oof[name][te] = sc_out[name]
        print(f"  fold {k+1}/10 done")
    disjoint = {}
    for name, s in oof.items():
        v = ~np.isnan(s)
        disjoint[name] = boot_ci(y[v], s[v])
        print(f"[B] {name:20s} {disjoint[name]['auc']:.3f}")

    OUT.write_text(json.dumps({
        "task": "rare safety-critical road user/hazard detection (non-circular)",
        "features": FEATURES, "n_features": len(FEATURES),
        "n_clips": int(len(df)), "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "protocol_a_pooled": pooled,
        "protocol_b_scene_disjoint": disjoint,
    }, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
