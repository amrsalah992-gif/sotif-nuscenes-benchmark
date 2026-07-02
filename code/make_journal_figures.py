#!/usr/bin/env python3
"""Journal-version figures built from verified result JSONs.

Outputs:
  figures/fig_protocol_comparison.png  - pooled vs scene-disjoint AUC (95% CI)
  figures/fig_domain_alignment.png     - synthetic score densities before/after
                                          feature alignment vs real nominal
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS = PROJECT_ROOT / "results" / "rigor_experiment_summary.json"
RESULTS_MINI = PROJECT_ROOT / "results" / "rigor_experiment_summary_mini.json"
DATA_PATH = PROJECT_ROOT / "data/processed/nuscenes_features.csv"

FEATURE_COLUMNS = [
    "velocity", "acceleration", "jerk", "yaw",
    "num_objects", "num_vehicles", "num_pedestrians",
    "min_distance_to_object", "time_of_day",
    "is_night", "has_rain", "has_jaywalker",
    "has_difficult_lighting", "has_construction", "high_pedestrian_activity",
]


def _panel(ax, summary, methods, title, show_ylabel, show_legend):
    pooled = summary["protocol_a_pooled_bootstrap"]
    loso = summary["protocol_b_leave_one_scene_out"]
    x = np.arange(len(methods))
    w = 0.38

    def vals(block):
        auc = np.array([block[m]["auc"] for m in methods])
        lo = np.array([block[m]["ci_low"] for m in methods])
        hi = np.array([block[m]["ci_high"] for m in methods])
        return auc, np.vstack([np.maximum(auc - lo, 0), np.maximum(hi - auc, 0)])

    p_auc, p_err = vals(pooled)
    l_auc, l_err = vals(loso)
    ax.bar(x - w / 2, p_auc, w, yerr=p_err, capsize=2, color="#9DB4C0",
           label="Pooled (shares scenes)", edgecolor="white")
    ax.bar(x + w / 2, l_auc, w, yerr=l_err, capsize=2, color="#2E86AB",
           label="Scene-disjoint (held-out)", edgecolor="white")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    if show_ylabel:
        ax.set_ylabel("AUC-ROC (95% CI)", fontsize=10)
    if show_legend:
        ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, axis="y", alpha=0.3)


def protocol_comparison_figure(summary):
    """Two panels: small pilot (collapse under scene-disjoint eval) vs full
    dataset (gap vanishes). Order methods consistently by full scene-disjoint AUC."""
    full_loso = summary["protocol_b_leave_one_scene_out"]
    methods = sorted(
        [m for m in summary["protocol_a_pooled_bootstrap"] if m in full_loso],
        key=lambda m: full_loso[m]["auc"], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    if RESULTS_MINI.exists():
        mini = json.loads(RESULTS_MINI.read_text())
        _panel(axes[0], mini, methods, "(a) Pilot subset (404 clips, 10 scenes)",
               True, True)
        _panel(axes[1], summary, methods,
               "(b) Full nuScenes (34,149 clips, 850 scenes)", False, False)
    else:
        _panel(axes[0], summary, methods, "Full dataset", True, True)
        axes[1].axis("off")
    fig.tight_layout()
    out = FIG_DIR / "fig_protocol_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def domain_alignment_figure():
    df = pd.read_csv(DATA_PATH)
    labels = df["sotif_label"].values
    nom = df.loc[labels == "nominal", FEATURE_COLUMNS].values
    nom_mean, nom_std = nom.mean(0), nom.std(0) + 1e-9

    sys.path.insert(0, str(PROJECT_ROOT.parent / "CARLA" / "experiments"))
    from carla_simulator import CARLASimulator
    raw = CARLASimulator(seed=42).generate_all_scenarios(samples_per_scenario=50)
    # build synthetic feature matrix (context flags zero, matching transfer study)
    syn = np.zeros((len(raw), len(FEATURE_COLUMNS)))
    syn[:, 0] = raw["velocity"]; syn[:, 1] = raw["acceleration"]; syn[:, 2] = raw["jerk"]
    syn[:, 3] = raw["yaw_angle"]; syn[:, 4] = raw["object_count"]
    syn[:, 5] = raw["vehicle_count"]; syn[:, 6] = raw["pedestrian_count"]
    syn[:, 7] = raw["min_distance"]; syn[:, 8] = raw["time_of_day"]
    syn_mean, syn_std = syn.mean(0), syn.std(0) + 1e-9

    Zn = (nom - nom_mean) / nom_std
    model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Zn)
    s_nom = -model.score_samples(Zn)
    s_un = -model.score_samples((syn - nom_mean) / nom_std)
    syn_al = (syn - syn_mean) / syn_std * nom_std + nom_mean
    s_al = -model.score_samples((syn_al - nom_mean) / nom_std)

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bins = np.linspace(min(s_nom.min(), s_al.min()), max(s_un.max(), s_nom.max()), 30)
    ax.hist(s_nom, bins=bins, density=True, alpha=0.7, color="#2E86AB", label="Real nominal")
    ax.hist(s_un, bins=bins, density=True, alpha=0.6, color="#C73E1D",
            label="Synthetic (unaligned)")
    ax.hist(s_al, bins=bins, density=True, alpha=0.6, color="#F18F01",
            label="Synthetic (aligned)")
    ax.set_xlabel("One-Class SVM anomaly score", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "fig_domain_alignment.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def detection_figure():
    """ROC + per-category anomaly-score densities under the rigor protocol
    (nominal-only standardization), so figures match the AUC table."""
    df = pd.read_csv(DATA_PATH)
    labels = df["sotif_label"].values
    X = df[FEATURE_COLUMNS].values
    y = (labels != "nominal").astype(int)
    nom = labels == "nominal"
    sc = StandardScaler().fit(X[nom])
    Xtr, Xall = sc.transform(X[nom]), sc.transform(X)

    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Xtr)
    s_ocsvm = -ocsvm.score_samples(Xall)
    lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(Xtr)
    s_lof = -lof.score_samples(Xall)
    iso = IsolationForest(n_estimators=200, random_state=42).fit(Xtr)
    s_iso = -iso.score_samples(Xall)
    nn = NearestNeighbors(n_neighbors=min(5, len(Xtr))).fit(Xtr)
    s_knn = nn.kneighbors(Xall)[0].mean(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for s, name in [(s_knn, "kNN distance"), (s_lof, "LOF"),
                    (s_ocsvm, "One-Class SVM"), (s_iso, "Isolation Forest")]:
        fpr, tpr, _ = roc_curve(y, s)
        ax1.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={roc_auc_score(y, s):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax1.set_xlabel("False positive rate", fontsize=10)
    ax1.set_ylabel("True positive rate", fontsize=10)
    ax1.set_title("(a) ROC, pooled protocol", fontsize=10)
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(True, alpha=0.3)

    cats = ["nominal", "unknown_safe", "unknown_unsafe", "known_unsafe"]
    colors = ["#2E86AB", "#9DB4C0", "#F18F01", "#C73E1D"]
    means = {}
    lo, hi = np.percentile(s_ocsvm, [1, 99])
    bins = np.linspace(lo, hi, 40)
    for c, col in zip(cats, colors):
        m = labels == c
        if m.sum() == 0:
            continue
        means[c] = float(s_ocsvm[m].mean())
        ax2.hist(s_ocsvm[m], bins=bins, density=True, alpha=0.55, color=col,
                 label=f"{c.replace('_', ' ')} (n={int(m.sum())})")
    ax2.set_xlabel("One-Class SVM anomaly score", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.set_title("(b) Score density by SOTIF category", fontsize=10)
    ax2.legend(fontsize=7)
    ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "fig_detection.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}; category means = "
          + ", ".join(f"{k}:{v:.2f}" for k, v in means.items()))


def main():
    summary = json.loads(RESULTS.read_text())
    protocol_comparison_figure(summary)
    domain_alignment_figure()
    detection_figure()


if __name__ == "__main__":
    main()
