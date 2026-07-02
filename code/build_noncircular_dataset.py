#!/usr/bin/env python3
"""Build a non-circular anomaly-detection dataset from nuScenes.

The original SOTIF labels were deterministic threshold rules on the same
kinematic features fed to the detectors, so any detector trivially recovered
them (AUC ~ 1.0). Here the anomaly ground truth is *semantic*: a clip is
positive if it contains at least one rare, safety-critical road user or hazard
(animal, child, wheelchair, stroller, personal-mobility device, police officer,
emergency vehicle, or road debris). This label is independent of the kinematic /
density features used by the detectors, so the task is genuinely non-trivial.

Also attaches the recording city (for the Boston->Singapore domain-shift study).

Outputs data/processed/nuscenes_features_v2.csv.
"""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META = PROJECT_ROOT / "data/nuscenes/v1.0-trainval"
FEATURES = PROJECT_ROOT / "data/processed/nuscenes_features.csv"
OUT = PROJECT_ROOT / "data/processed/nuscenes_features_v2.csv"

# Rare, safety-critical categories. Construction is deliberately EXCLUDED:
# at ~37% prevalence it is a common ODD condition in nuScenes, not an edge case.
RARE_CATEGORIES = {
    "animal",
    "human.pedestrian.child",
    "human.pedestrian.wheelchair",
    "human.pedestrian.stroller",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
    "movable_object.debris",
}


def load(name):
    return json.load(open(META / name))


def main():
    instance_cat = {i["token"]: i["category_token"] for i in load("instance.json")}
    cat_name = {c["token"]: c["name"] for c in load("category.json")}
    log_loc = {l["token"]: l["location"] for l in load("log.json")}
    scene_log = {s["token"]: s["log_token"] for s in load("scene.json")}

    rare_samples = defaultdict(bool)
    for a in load("sample_annotation.json"):
        if cat_name[instance_cat[a["instance_token"]]] in RARE_CATEGORIES:
            rare_samples[a["sample_token"]] = True

    df = pd.read_csv(FEATURES)
    df["rare_event"] = df["sample_token"].map(lambda t: int(rare_samples[t]))
    df["city"] = df["scene_token"].map(lambda t: log_loc[scene_log[t]])
    df["is_boston"] = (df["city"].str.startswith("boston")).astype(int)

    df.to_csv(OUT, index=False)
    n = len(df)
    pos = int(df["rare_event"].sum())
    print(f"wrote {OUT}")
    print(f"  clips: {n}")
    print(f"  rare-event positives: {pos} ({100*pos/n:.1f}%)")
    print(f"  scenes with a positive: "
          f"{df[df.rare_event==1]['scene_token'].nunique()}/{df['scene_token'].nunique()}")
    print(f"  Boston clips: {int(df.is_boston.sum())}, Singapore clips: {int((1-df.is_boston).sum())}")


if __name__ == "__main__":
    main()
