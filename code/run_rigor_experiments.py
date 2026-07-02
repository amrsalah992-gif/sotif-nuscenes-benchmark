#!/usr/bin/env python3
"""Additional rigor experiments for the journal version.

Adds, on top of run_paper_experiments.py:
  1. Bootstrap 95% CI for AUC-ROC (pooled, random-split-free one-class scoring).
  2. Leave-one-scene-out (scene-disjoint) evaluation to expose intra-scene
     frame leakage in the naive pooled protocol.
  3. Extra one-class baselines: PCA reconstruction error, Mahalanobis distance,
     kNN mean-distance.
  4. Feature-alignment (recentering) study for synthetic edge-case transfer.

All numbers are computed from data/processed/nuscenes_features.csv and the
open synthetic generator; nothing is hardcoded. Writes
results/rigor_experiment_summary.json.
"""

import json
import sys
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

import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.environ.get(
    "NUS_FEATURES", PROJECT_ROOT / "data/processed/nuscenes_features.csv"))
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NAME = os.environ.get("RIGOR_OUT", "rigor_experiment_summary.json")
RNG = np.random.default_rng(42)

FEATURE_COLUMNS = [
    "velocity", "acceleration", "jerk", "yaw",
    "num_objects", "num_vehicles", "num_pedestrians",
    "min_distance_to_object", "time_of_day",
    "is_night", "has_rain", "has_jaywalker",
    "has_difficult_lighting", "has_construction", "high_pedestrian_activity",
]


# ---------- one-class scorers (higher score = more anomalous) ----------

def ocsvm_scores(X_train, X_test):
    m = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(X_train)
    return -m.score_samples(X_test)


def iforest_scores(X_train, X_test):
    m = IsolationForest(n_estimators=100, max_samples=min(256, len(X_train)),
                        contamination=0.1, random_state=42).fit(X_train)
    return -m.score_samples(X_test)


def lof_scores(X_train, X_test):
    n_neighbors = min(20, max(2, len(X_train) - 1))
    m = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True).fit(X_train)
    return -m.score_samples(X_test)


def pca_recon_scores(X_train, X_test):
    n_comp = min(X_train.shape[1], max(1, len(X_train) - 1), 8)
    p = PCA(n_components=n_comp).fit(X_train)
    recon = p.inverse_transform(p.transform(X_test))
    return np.sqrt(((X_test - recon) ** 2).sum(axis=1))


def mahalanobis_scores(X_train, X_test):
    cov = EmpiricalCovariance().fit(X_train)
    return cov.mahalanobis(X_test)


def knn_scores(X_train, X_test):
    k = min(5, max(1, len(X_train) - 1))
    nn = NearestNeighbors(n_neighbors=k).fit(X_train)
    dist, _ = nn.kneighbors(X_test)
    return dist.mean(axis=1)


SCORERS = {
    "One-Class SVM": ocsvm_scores,
    "Isolation Forest": iforest_scores,
    "LOF": lof_scores,
    "PCA reconstruction": pca_recon_scores,
    "Mahalanobis": mahalanobis_scores,
    "kNN distance": knn_scores,
}


def bootstrap_auc_ci(y_true, scores, n_boot=1000):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    idx = np.arange(len(y_true))
    aucs = []
    for _ in range(n_boot):
        sample = RNG.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y_true[sample])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[sample], scores[sample]))
    aucs = np.array(aucs)
    return {
        "auc": float(roc_auc_score(y_true, scores)),
        "ci_low": float(np.percentile(aucs, 2.5)),
        "ci_high": float(np.percentile(aucs, 97.5)),
        "n_boot_effective": int(len(aucs)),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    labels = df["sotif_label"].values
    y = (labels != "nominal").astype(int)
    scenes = df["scene_name"].values

    # ---- Protocol A: naive pooled (train nominal, score all) with bootstrap CI ----
    scaler = StandardScaler().fit(df.loc[labels == "nominal", FEATURE_COLUMNS].values)
    X_all = scaler.transform(df[FEATURE_COLUMNS].values)
    X_nominal = X_all[labels == "nominal"]

    pooled = {}
    for name, scorer in SCORERS.items():
        s = scorer(X_nominal, X_all)
        pooled[name] = bootstrap_auc_ci(y, s)

    # ---- Protocol B: scene-disjoint via grouped K-fold ----
    # Every clip is scored out-of-fold by a model that never saw its scene.
    raw_all = df[FEATURE_COLUMNS].values
    n_scenes = len(np.unique(scenes))
    n_splits = min(10, n_scenes)
    gkf = GroupKFold(n_splits=n_splits)
    loso_scores = {name: np.full(len(df), np.nan) for name in SCORERS}
    for train_idx, test_idx in gkf.split(raw_all, y, groups=scenes):
        nominal_train = train_idx[labels[train_idx] == "nominal"]
        if len(nominal_train) < 10:
            continue
        sc = StandardScaler().fit(raw_all[nominal_train])
        Xtr = sc.transform(raw_all[nominal_train])
        Xte = sc.transform(raw_all[test_idx])
        for name, scorer in SCORERS.items():
            loso_scores[name][test_idx] = scorer(Xtr, Xte)

    loso = {}
    for name, s in loso_scores.items():
        valid = ~np.isnan(s)
        if valid.sum() == 0 or len(np.unique(y[valid])) < 2:
            continue
        loso[name] = bootstrap_auc_ci(y[valid], s[valid])

    # distribution of per-scene OCSVM AUC (scenes with both classes)
    s_ocsvm = loso_scores["One-Class SVM"]
    per_scene_aucs = []
    for scene in np.unique(scenes):
        m = (scenes == scene) & (~np.isnan(s_ocsvm))
        if m.sum() > 0 and len(np.unique(y[m])) == 2:
            per_scene_aucs.append(float(roc_auc_score(y[m], s_ocsvm[m])))
    per_scene = {
        "n_scenes_scored": len(per_scene_aucs),
        "mean": float(np.mean(per_scene_aucs)) if per_scene_aucs else None,
        "std": float(np.std(per_scene_aucs)) if per_scene_aucs else None,
        "min": float(np.min(per_scene_aucs)) if per_scene_aucs else None,
        "max": float(np.max(per_scene_aucs)) if per_scene_aucs else None,
        "frac_below_0.7": float(np.mean(np.array(per_scene_aucs) < 0.7)) if per_scene_aucs else None,
    }

    # ---- Protocol C: synthetic transfer with/without feature alignment ----
    sys.path.insert(0, str(PROJECT_ROOT.parent / "CARLA" / "experiments"))
    from carla_simulator import CARLASimulator

    raw = CARLASimulator(seed=42).generate_all_scenarios(samples_per_scenario=50)
    syn = pd.DataFrame({
        "velocity": raw["velocity"], "acceleration": raw["acceleration"],
        "jerk": raw["jerk"], "yaw": raw["yaw_angle"],
        "num_objects": raw["object_count"], "num_vehicles": raw["vehicle_count"],
        "num_pedestrians": raw["pedestrian_count"],
        "min_distance_to_object": raw["min_distance"], "time_of_day": raw["time_of_day"],
        "is_night": 0, "has_rain": 0, "has_jaywalker": 0,
        "has_difficult_lighting": 0, "has_construction": 0, "high_pedestrian_activity": 0,
    })

    nom_raw = df.loc[labels == "nominal", FEATURE_COLUMNS].values
    nom_mean, nom_std = nom_raw.mean(0), nom_raw.std(0) + 1e-9
    syn_raw = syn[FEATURE_COLUMNS].values
    syn_mean, syn_std = syn_raw.mean(0), syn_raw.std(0) + 1e-9

    Z_nom = (nom_raw - nom_mean) / nom_std
    model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Z_nom)
    nom_score = (-model.score_samples(Z_nom)).mean()
    nom_flagged = float(np.mean(model.predict(Z_nom) == -1))

    Z_syn_unaligned = (syn_raw - nom_mean) / nom_std
    syn_unaligned = -model.score_samples(Z_syn_unaligned)
    flag_unaligned = float(np.mean(model.predict(Z_syn_unaligned) == -1))

    # First/second-moment (CORAL-style) alignment: map synthetic to nominal statistics
    syn_aligned_feat = (syn_raw - syn_mean) / syn_std * nom_std + nom_mean
    Z_syn_aligned = (syn_aligned_feat - nom_mean) / nom_std
    syn_aligned = -model.score_samples(Z_syn_aligned)
    flag_aligned = float(np.mean(model.predict(Z_syn_aligned) == -1))

    # Domain-gap AUC: how separable are real-nominal vs synthetic from anomaly score?
    y_dom = np.r_[np.zeros(len(Z_nom)), np.ones(len(syn_unaligned))]
    gap_auc_unaligned = float(roc_auc_score(
        y_dom, np.r_[-model.score_samples(Z_nom), syn_unaligned]))
    gap_auc_aligned = float(roc_auc_score(
        y_dom, np.r_[-model.score_samples(Z_nom), syn_aligned]))

    transfer = {
        "nominal_mean_score": float(nom_score),
        "nominal_flagged_rate": nom_flagged,
        "synthetic_mean_score_unaligned": float(syn_unaligned.mean()),
        "synthetic_mean_score_aligned": float(syn_aligned.mean()),
        "synthetic_flagged_rate_unaligned": flag_unaligned,
        "synthetic_flagged_rate_aligned": flag_aligned,
        "domain_gap_auc_unaligned": gap_auc_unaligned,
        "domain_gap_auc_aligned": gap_auc_aligned,
    }

    # ---- Curated vs uncurated training (consistent nominal-scaled protocol) ----
    # Uncurated = random mixed clips of the SAME size as the curated nominal set.
    n_nominal = int((labels == "nominal").sum())
    curated_auc = roc_auc_score(y, ocsvm_scores(X_nominal, X_all))
    uncurated = []
    all_idx = np.arange(len(df))
    for seed in range(5):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(all_idx, size=n_nominal, replace=False)
        s = ocsvm_scores(X_all[chosen], X_all)
        uncurated.append(float(roc_auc_score(y, s)))
    curated_vs_uncurated = {
        "n_curated": n_nominal,
        "n_uncurated": n_nominal,
        "curated_nominal_only_auc": float(curated_auc),
        "uncurated_random_mixed_auc_mean": float(np.mean(uncurated)),
        "uncurated_random_mixed_auc_std": float(np.std(uncurated)),
    }

    summary = {
        "protocol_a_pooled_bootstrap": pooled,
        "curated_vs_uncurated": curated_vs_uncurated,
        "protocol_b_leave_one_scene_out": loso,
        "protocol_b_per_scene_ocsvm_auc": per_scene,
        "nominal_scene_distribution": {
            str(k): int(v) for k, v in
            df.loc[labels == "nominal", "scene_name"].value_counts().items()
        },
        "protocol_c_synthetic_transfer_alignment": transfer,
        "notes": {
            "protocol_a": "Naive pooled scoring; train/test share scenes -> optimistic.",
            "protocol_b": "Scene-disjoint; each clip scored by model blind to its scene.",
            "protocol_c": "First/second-moment feature alignment for synthetic transfer.",
        },
    }

    out = OUTPUT_DIR / OUT_NAME
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")
    return summary


if __name__ == "__main__":
    main()
