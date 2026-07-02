#!/usr/bin/env python3
"""Figures for the reframed paper (honest non-circular results)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

deep = json.loads((RES / "deep_summary.json").read_text())
base = json.loads((RES / "noncircular_summary.json").read_text())
dom = json.loads((RES / "domainshift_summary.json").read_text())
torchd = json.loads((RES / "torch_deep_summary.json").read_text())

# Classical detectors (+GMM) from the sklearn run; deep detectors from torch.
CLASSICAL = ["One-Class SVM", "Isolation Forest", "LOF", "PCA reconstruction",
             "Mahalanobis", "kNN distance", "GMM"]


def _merged(proto):
    out = {k: deep[proto][k] for k in CLASSICAL}
    out.update(torchd[proto])  # AE, VAE, Deep SVDD, RealNVP flow
    return out


def fig_pooled_vs_disjoint():
    A = _merged("protocol_a_pooled")
    B = _merged("protocol_b_scene_disjoint")
    methods = sorted(A, key=lambda m: A[m]["auc"], reverse=True)
    x = np.arange(len(methods))
    w = 0.38
    pa = [A[m]["auc"] for m in methods]
    pb = [B[m]["auc"] for m in methods]
    ea = [[A[m]["auc"] - A[m]["ci_low"] for m in methods],
          [A[m]["ci_high"] - A[m]["auc"] for m in methods]]
    eb = [[B[m]["auc"] - B[m]["ci_low"] for m in methods],
          [B[m]["ci_high"] - B[m]["auc"] for m in methods]]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x - w/2, pa, w, yerr=ea, capsize=3, label="Pooled", color="#c0504d")
    ax.bar(x + w/2, pb, w, yerr=eb, capsize=3, label="Scene-disjoint", color="#4472c4")
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.text(len(methods)-0.5, 0.51, "chance", color="gray", fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (torch)", "") for m in methods],
                       rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Rare-event detection: pooled evaluation overstates skill; "
                 "scene-disjoint collapses to chance")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pooled_vs_disjoint.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_pooled_vs_disjoint.png")


def fig_regimes():
    # best AUC per regime (scene-disjoint where applicable)
    ds = dom["domain_shift"]["auc"]
    sup = dom["supervised_topline"]
    best_dom = max(ds.values(), key=lambda v: v["auc"])
    best_sup = max(sup.values(), key=lambda v: v["auc"])
    # best unsupervised scene-disjoint across both feature sets
    b_base = max(base["protocol_b_scene_disjoint"].values(), key=lambda v: v["auc"])
    b_rich = max(deep["protocol_b_scene_disjoint"].values(), key=lambda v: v["auc"])
    best_uns = b_base if b_base["auc"] >= b_rich["auc"] else b_rich

    labels = ["Domain detection\n(Boston vs Singapore)",
              "Supervised rare-event\n(labels, scene-disjoint)",
              "Unsupervised rare-event\n(one-class, scene-disjoint)"]
    vals = [best_dom["auc"], best_sup["auc"], best_uns["auc"]]
    errs = [[best_dom["auc"]-best_dom["ci_low"], best_sup["auc"]-best_sup["ci_low"],
             best_uns["auc"]-best_uns["ci_low"]],
            [best_dom["ci_high"]-best_dom["auc"], best_sup["ci_high"]-best_sup["auc"],
             best_uns["ci_high"]-best_uns["auc"]]]
    colors = ["#70ad47", "#ed7d31", "#4472c4"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors)
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.text(2.4, 0.515, "chance", color="gray", fontsize=8, ha="right")
    ax.set_ylabel("AUC-ROC (best detector)")
    ax.set_ylim(0.4, 1.05)
    ax.set_title("The features are informative; the one-class framing is the bottleneck")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_regimes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_regimes.png")


def fig_per_category():
    pc = json.loads((RES / "per_category_summary.json").read_text())["per_category"]
    short = {"animal": "animal", "human.pedestrian.child": "child",
             "human.pedestrian.wheelchair": "wheelchair",
             "human.pedestrian.stroller": "stroller",
             "human.pedestrian.personal_mobility": "pers. mobility",
             "human.pedestrian.police_officer": "police officer",
             "vehicle.emergency.ambulance": "ambulance",
             "vehicle.emergency.police": "emerg. police",
             "movable_object.debris": "debris"}
    items = [(short[k], v) for k, v in pc.items() if "supervised_auc" in v]
    items.sort(key=lambda kv: kv[1]["supervised_auc"], reverse=True)
    labels = [k for k, _ in items]
    sup = [v["supervised_auc"] for _, v in items]
    uns = [v["unsupervised_knn_auc"] for _, v in items]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    ax.bar(x - w/2, sup, w, label="Supervised (labels)", color="#ed7d31")
    ax.bar(x + w/2, uns, w, label="Unsupervised (kNN)", color="#4472c4")
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.text(len(labels)-0.5, 0.51, "chance", color="gray", fontsize=8, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AUC-ROC (scene-disjoint)")
    ax.set_ylim(0.2, 1.0)
    ax.set_title("Per-category detectability: supervision recovers most categories; "
                 "unsupervised detection is near chance")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_category.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_per_category.png")


if __name__ == "__main__":
    fig_pooled_vs_disjoint()
    fig_regimes()
    fig_per_category()
