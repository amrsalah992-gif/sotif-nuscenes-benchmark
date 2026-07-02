#!/usr/bin/env python3
"""Add richer, category-agnostic per-object geometry/motion features.

These summarize the spatial configuration and motion of ALL surrounding objects
without encoding object category, so they remain non-circular w.r.t. the
rare-event label while giving deep detectors a more expressive representation.

Adds to nuscenes_features_v2.csv -> nuscenes_features_v3.csv:
  obj_range_min/mean/std, obj_frac_within_10m/20m, obj_area_mean/std,
  obj_lidarpts_mean, obj_frac_moving, obj_bearing_std, n_ann.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META = PROJECT_ROOT / "data/nuscenes/v1.0-trainval"
IN = PROJECT_ROOT / "data/processed/nuscenes_features_v2.csv"
OUT = PROJECT_ROOT / "data/processed/nuscenes_features_v3.csv"

MOVING_ATTRS = {"vehicle.moving", "pedestrian.moving", "cycle.with_rider"}


def load(name):
    return json.load(open(META / name))


def main():
    attr_name = {a["token"]: a["name"] for a in load("attribute.json")}
    anns_by_sample = defaultdict(list)
    for a in load("sample_annotation.json"):
        anns_by_sample[a["sample_token"]].append(a)

    df = pd.read_csv(IN)
    ego = df.set_index("sample_token")[["x", "y", "yaw"]].to_dict("index")

    rows = []
    for tok in df["sample_token"]:
        anns = anns_by_sample.get(tok, [])
        e = ego[tok]
        ranges, areas, lidarpts, bearings, moving = [], [], [], [], 0
        for a in anns:
            dx = a["translation"][0] - e["x"]
            dy = a["translation"][1] - e["y"]
            ranges.append(math.hypot(dx, dy))
            areas.append(a["size"][0] * a["size"][1])
            lidarpts.append(a.get("num_lidar_pts", 0))
            bearings.append(math.atan2(dy, dx) - e["yaw"])
            if any(attr_name.get(t) in MOVING_ATTRS for t in a.get("attribute_tokens", [])):
                moving += 1
        n = len(anns)
        r = np.array(ranges) if ranges else np.array([np.nan])
        rows.append({
            "sample_token": tok,
            "n_ann": n,
            "obj_range_min": float(np.nanmin(r)) if n else 0.0,
            "obj_range_mean": float(np.nanmean(r)) if n else 0.0,
            "obj_range_std": float(np.nanstd(r)) if n else 0.0,
            "obj_frac_within_10m": float(np.mean(r < 10)) if n else 0.0,
            "obj_frac_within_20m": float(np.mean(r < 20)) if n else 0.0,
            "obj_area_mean": float(np.mean(areas)) if n else 0.0,
            "obj_area_std": float(np.std(areas)) if n else 0.0,
            "obj_lidarpts_mean": float(np.mean(lidarpts)) if n else 0.0,
            "obj_frac_moving": float(moving / n) if n else 0.0,
            "obj_bearing_std": float(np.std(bearings)) if n else 0.0,
        })
    rich = pd.DataFrame(rows)
    out = df.merge(rich, on="sample_token", how="left")
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}  ({len(out)} rows, {out.shape[1]} cols)")
    print("new cols:", [c for c in rich.columns if c != "sample_token"])


if __name__ == "__main__":
    main()
