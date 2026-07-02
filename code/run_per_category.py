#!/usr/bin/env python3
"""Per-rare-category difficulty analysis.

For each rare safety-critical category, define a one-vs-normal detection task
(positive = clip contains that category; negative = clip contains NO rare
entity) and report, under scene-disjoint GroupKFold:
  * best unsupervised AUC (kNN on base features, trained on normal only), and
  * supervised AUC (gradient boosting on all features).
This reveals which triggering conditions carry any detectable signal and whether
the near-chance aggregate result hides an easier subclass.

Writes results/per_category_summary.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data/nuscenes/v1.0-trainval"
DATA = ROOT / "data/processed/nuscenes_features_v3.csv"
OUT = ROOT / "results/per_category_summary.json"

BASE = ["velocity", "acceleration", "jerk", "yaw", "num_objects", "num_vehicles",
        "num_pedestrians", "min_distance_to_object", "time_of_day", "is_night",
        "has_rain", "has_jaywalker", "has_difficult_lighting", "has_construction",
        "high_pedestrian_activity"]
RICH = ["n_ann", "obj_range_min", "obj_range_mean", "obj_range_std",
        "obj_frac_within_10m", "obj_frac_within_20m", "obj_area_mean",
        "obj_area_std", "obj_lidarpts_mean", "obj_frac_moving", "obj_bearing_std"]
ALL = BASE + RICH

RARE = ["animal", "human.pedestrian.child", "human.pedestrian.wheelchair",
        "human.pedestrian.stroller", "human.pedestrian.personal_mobility",
        "human.pedestrian.police_officer", "vehicle.emergency.ambulance",
        "vehicle.emergency.police", "movable_object.debris"]


def load(n):
    return json.load(open(META / n))


def main():
    inst = {i["token"]: i["category_token"] for i in load("instance.json")}
    catname = {c["token"]: c["name"] for c in load("category.json")}
    per_cat = defaultdict(set)  # category -> set(sample_token)
    for a in load("sample_annotation.json"):
        cn = catname[inst[a["instance_token"]]]
        if cn in RARE:
            per_cat[cn].add(a["sample_token"])

    df = pd.read_csv(DATA).fillna(0.0)
    scenes_all = df["scene_token"].values
    normal_mask = df["rare_event"].values == 0
    Xall = df[ALL].values.astype(float)
    Xbase = df[BASE].values.astype(float)

    results = {}
    for cat in RARE:
        pos = df["sample_token"].isin(per_cat[cat]).values
        keep = pos | normal_mask  # this category vs. fully-normal clips
        y = pos[keep].astype(int)
        if y.sum() < 20:
            results[cat] = {"n_positive": int(pos.sum()), "note": "too few positives"}
            print(f"{cat:38s} n_pos={int(pos.sum())} (skipped)")
            continue
        sc_k = scenes_all[keep]
        Xa, Xb = Xall[keep], Xbase[keep]
        norm_k = (~pos[keep])

        # supervised (all features), scene-disjoint
        gkf = GroupKFold(n_splits=min(5, len(np.unique(sc_k))))
        sup = np.full(len(y), np.nan)
        uns = np.full(len(y), np.nan)
        for tr, te in gkf.split(Xa, y, groups=sc_k):
            s = StandardScaler().fit(Xa[tr])
            clf = HistGradientBoostingClassifier(random_state=42).fit(s.transform(Xa[tr]), y[tr])
            sup[te] = clf.predict_proba(s.transform(Xa[te]))[:, 1]
            # unsupervised kNN on base features, trained on normal of train scenes
            ntr = tr[norm_k[tr]]
            sb = StandardScaler().fit(Xb[ntr])
            nn = NearestNeighbors(n_neighbors=5).fit(sb.transform(Xb[ntr]))
            uns[te] = nn.kneighbors(sb.transform(Xb[te]))[0].mean(1)
        results[cat] = {
            "n_positive": int(pos.sum()),
            "supervised_auc": float(roc_auc_score(y, sup)),
            "unsupervised_knn_auc": float(roc_auc_score(y, uns)),
        }
        print(f"{cat:38s} n_pos={int(pos.sum()):5d}  "
              f"sup={results[cat]['supervised_auc']:.3f}  "
              f"uns={results[cat]['unsupervised_knn_auc']:.3f}")

    OUT.write_text(json.dumps({"features_supervised": ALL, "features_unsup": BASE,
                               "per_category": results}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
