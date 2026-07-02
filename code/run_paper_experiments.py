#!/usr/bin/env python3
"""Reproducible experiments for Paper 2. Writes results/paper_experiment_summary.json."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data/processed/nuscenes_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS_KINEMATIC = [
    "velocity",
    "acceleration",
    "jerk",
    "yaw",
    "num_objects",
    "num_vehicles",
    "num_pedestrians",
    "min_distance_to_object",
    "time_of_day",
]

FEATURE_COLUMNS_CONTEXT = [
    "is_night",
    "has_rain",
    "has_jaywalker",
    "has_difficult_lighting",
    "has_construction",
    "high_pedestrian_activity",
]

FEATURE_COLUMNS = FEATURE_COLUMNS_KINEMATIC + FEATURE_COLUMNS_CONTEXT

MODEL_CONFIG = {
    "Isolation Forest": IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination=0.1,
        random_state=42,
    ),
    "One-Class SVM": OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"),
    "LOF": LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.1),
}


def load_data():
    df = pd.read_csv(DATA_PATH)
    labels = df["sotif_label"].values
    y_binary = np.array([0 if label == "nominal" else 1 for label in labels])
    return df, labels, y_binary


def fit_evaluate(X_train, X_test, y_test, model):
    model.fit(X_train)
    predictions = model.predict(X_test)
    if hasattr(model, "score_samples"):
        scores = -model.score_samples(X_test)
    else:
        scores = -model.decision_function(X_test)
    y_pred = (predictions == -1).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_test, scores)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "scores": scores,
        "predictions": y_pred,
    }


def sotif_aware_split(X_scaled, labels):
    nominal_mask = labels == "nominal"
    return X_scaled[nominal_mask], X_scaled


def run_model_suite(X_train, X_test, y_test):
    results = {}
    best_scores = None
    for name, model in MODEL_CONFIG.items():
        metrics = fit_evaluate(X_train, X_test, y_test, model)
        results[name] = {k: v for k, v in metrics.items() if k not in {"scores", "predictions"}}
        if name == "One-Class SVM":
            best_scores = metrics["scores"]
    return results, best_scores


def evaluate_feature_set(df, labels, y_binary, feature_columns):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_columns].values)
    X_train, X_test = sotif_aware_split(X_scaled, labels)
    return run_model_suite(X_train, X_test, y_binary)


def compute_obc(df):
    """Pilot ODD boundaries: night, rain, construction zone, highway-speed (>25 m/s)."""
    boundaries = {
        "night": bool(df["is_night"].any()),
        "rain": bool(df["has_rain"].any()),
        "construction": bool(df["has_construction"].any()),
        "highway_speed": bool((df["velocity"] > 25).any()),
    }
    return sum(boundaries.values()) / len(boundaries), boundaries


def compute_coverage_metrics(label_counts, total, df):
    categories = ["nominal", "unknown_safe", "unknown_unsafe", "known_unsafe"]
    represented = sum(1 for cat in categories if label_counts.get(cat, 0) > 0)
    probs = np.array(
        [label_counts.get(cat, 0) / total for cat in categories if label_counts.get(cat, 0) > 0]
    )
    ecdi = float(-np.sum(probs * np.log(probs + 1e-12)))
    unsafe = label_counts.get("unknown_unsafe", 0) + label_counts.get("known_unsafe", 0)
    obc, odd_boundaries = compute_obc(df)
    return {
        "sscr": represented / len(categories),
        "tcd": unsafe / total,
        "ecdi": ecdi,
        "obc": obc,
        "odd_boundaries_observed": odd_boundaries,
        "label_distribution": {k: int(v) for k, v in label_counts.items()},
    }


def compute_expert_label_agreement():
    expert_path = PROJECT_ROOT / "docs/label_audit/expert_labels.csv"
    if not expert_path.exists():
        return None
    audit = pd.read_csv(expert_path)
    mask = audit["expert_sotif_label"].astype(str).str.strip().ne("")
    if not mask.any():
        return None
    auto = audit.loc[mask, "auto_sotif_label"]
    expert = audit.loc[mask, "expert_sotif_label"]
    disagreements = int((auto != expert).sum())
    return {
        "n_audit_samples": int(mask.sum()),
        "cohens_kappa": float(cohen_kappa_score(expert, auto)),
        "n_disagreements": disagreements,
        "nominal_relabeled_to_unknown_safe": int(
            ((auto == "nominal") & (expert == "unknown_safe")).sum()
        ),
    }


def load_synthetic_edge_cases():
    carla_path = PROJECT_ROOT.parent / "CARLA" / "experiments"
    sys.path.insert(0, str(carla_path))
    from carla_simulator import CARLASimulator

    raw = CARLASimulator(seed=42).generate_all_scenarios(samples_per_scenario=50)
    scenario_flags = {
        "dense_traffic": {"high_pedestrian_activity": 1},
        "sudden_pedestrian": {"has_jaywalker": 1, "high_pedestrian_activity": 1},
        "complex_interaction": {},
        "adverse_weather": {"has_rain": 1, "is_night": 1, "has_difficult_lighting": 1},
        "odd_boundary": {"has_construction": 1},
    }
    rows = []
    for _, row in raw.iterrows():
        flags = scenario_flags.get(row["scenario_type"], {})
        rows.append(
            {
                "velocity": row["velocity"],
                "acceleration": row["acceleration"],
                "jerk": row["jerk"],
                "yaw": row["yaw_angle"],
                "num_objects": row["object_count"],
                "num_vehicles": row["vehicle_count"],
                "num_pedestrians": row["pedestrian_count"],
                "min_distance_to_object": row["min_distance"],
                "time_of_day": row["time_of_day"],
                "is_night": flags.get("is_night", 0),
                "has_rain": flags.get("has_rain", 0),
                "has_jaywalker": flags.get("has_jaywalker", 0),
                "has_difficult_lighting": flags.get("has_difficult_lighting", 0),
                "has_construction": flags.get("has_construction", 0),
                "high_pedestrian_activity": flags.get("high_pedestrian_activity", 0),
                "scenario_type": row["scenario_type"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_synthetic_cross_domain(df, labels, feature_columns):
    synthetic_df = load_synthetic_edge_cases()
    scaler = StandardScaler()
    X_real = scaler.fit_transform(df[feature_columns].values)
    X_synthetic = scaler.transform(synthetic_df[feature_columns].values)
    nominal_mask = labels == "nominal"
    model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    model.fit(X_real[nominal_mask])
    predictions = model.predict(X_synthetic)
    scores = -model.score_samples(X_synthetic)
    nominal_scores = -model.score_samples(X_real[nominal_mask])
    n_synthetic = len(synthetic_df)
    n_unsafe_real = int((labels != "nominal").sum())  # includes unknown_safe as non-nominal for detection task
    n_unsafe_real_strict = int(np.isin(labels, ["unknown_unsafe", "known_unsafe"]).sum())
    combined_total = len(df) + n_synthetic
    combined_tcd = (n_unsafe_real_strict + n_synthetic) / combined_total
    return {
        "n_synthetic_samples": n_synthetic,
        "scenario_types": synthetic_df["scenario_type"].value_counts().astype(int).to_dict(),
        "synthetic_anomaly_detection_rate": float(np.mean(predictions == -1)),
        "synthetic_score_mean": float(scores.mean()),
        "nuscenes_nominal_score_mean": float(nominal_scores.mean()),
        "combined_tcd_with_synthetic_edge_cases": float(combined_tcd),
        "nuscenes_only_tcd": float(n_unsafe_real_strict / len(df)),
    }


def compute_risk_scores(df, anomaly_scores):
    risk_factors = []
    for _, row in df.iterrows():
        severity = float(np.clip(11 - row["min_distance_to_object"], 1, 10))
        exposure = float(np.clip(row["num_objects"] / 2, 1, 10))
        uncontrollability = float(np.clip((row["velocity"] / 5) + (abs(row["acceleration"]) / 2), 1, 10))
        risk_factors.append((severity * exposure * uncontrollability) / 100.0)
    risk_factors = np.array(risk_factors)
    risk_scores = anomaly_scores * risk_factors
    corr = float(np.corrcoef(anomaly_scores, risk_scores)[0, 1])
    by_label = {}
    for label in sorted(df["sotif_label"].unique()):
        mask = df["sotif_label"].values == label
        by_label[label] = {
            "mean": float(risk_scores[mask].mean()),
            "std": float(risk_scores[mask].std()),
            "min": float(risk_scores[mask].min()),
            "max": float(risk_scores[mask].max()),
        }
    return {"pearson_r_anomaly_vs_risk": corr, "by_label": by_label}


def main():
    df, labels, y_binary = load_data()
    label_counts = df["sotif_label"].value_counts().to_dict()
    coverage = compute_coverage_metrics(label_counts, len(df), df)

    model_results, best_scores = evaluate_feature_set(df, labels, y_binary, FEATURE_COLUMNS)
    kinematic_results = evaluate_feature_set(df, labels, y_binary, FEATURE_COLUMNS_KINEMATIC)[0]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLUMNS].values)
    X_train_sotif, X_test = sotif_aware_split(X_scaled, labels)
    n_nominal = len(X_train_sotif)

    random_half = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(np.arange(len(labels)), size=202, replace=False)
        X_train_half = X_scaled[chosen]
        metrics = fit_evaluate(
            X_train_half,
            X_test,
            y_binary,
            OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"),
        )
        random_half.append({"seed": seed, "n_train": 202, "auc_roc": metrics["auc_roc"], "f1": metrics["f1"]})

    risk = compute_risk_scores(df, best_scores)
    synthetic = evaluate_synthetic_cross_domain(df, labels, FEATURE_COLUMNS)
    label_audit = compute_expert_label_agreement()

    score_stats = {}
    for label in sorted(df["sotif_label"].unique()):
        mask = labels == label
        score_stats[label] = {
            "mean": float(best_scores[mask].mean()),
            "std": float(best_scores[mask].std()),
        }

    summary = {
        "dataset": {
            "name": "nuScenes mini",
            "n_samples": int(len(df)),
            "n_features_kinematic": len(FEATURE_COLUMNS_KINEMATIC),
            "n_features_full": len(FEATURE_COLUMNS),
            "n_nominal_train": int(n_nominal),
        },
        "coverage_metrics": coverage,
        "model_results_full_features": model_results,
        "model_results_kinematic_only": kinematic_results,
        "feature_ablation_one_class_svm": {
            "kinematic_auc": kinematic_results["One-Class SVM"]["auc_roc"],
            "full_auc": model_results["One-Class SVM"]["auc_roc"],
        },
        "score_stats_one_class_svm": score_stats,
        "random_half_dataset_baseline_ocsvm": {
            "runs": random_half,
            "auc_mean": float(np.mean([r["auc_roc"] for r in random_half])),
            "auc_std": float(np.std([r["auc_roc"] for r in random_half])),
            "f1_mean": float(np.mean([r["f1"] for r in random_half])),
        },
        "synthetic_edge_case_augmentation": synthetic,
        "expert_label_audit": label_audit,
        "risk_scoring": risk,
        "labeling_rules": {
            "known_unsafe": "velocity > 15 m/s AND min_distance_to_object < 5 m",
            "unknown_unsafe": "(acceleration > 3 AND num_objects > 10) OR (velocity > 20 AND num_pedestrians > 5)",
            "unknown_safe": "num_objects > 15 OR velocity > 25 m/s",
            "nominal": "otherwise",
        },
    }

    out_path = OUTPUT_DIR / "paper_experiment_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
