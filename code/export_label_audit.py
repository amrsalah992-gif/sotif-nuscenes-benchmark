#!/usr/bin/env python3
"""Export stratified samples for expert SOTIF label review."""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data/processed/nuscenes_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs/label_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REVIEW_COLUMNS = [
    "sample_token",
    "scene_name",
    "scene_description",
    "velocity",
    "acceleration",
    "num_objects",
    "num_pedestrians",
    "min_distance_to_object",
    "is_night",
    "has_rain",
    "has_jaywalker",
    "has_difficult_lighting",
    "auto_sotif_label",
    "expert_sotif_label",
    "reviewer_notes",
]


def export_audit_set(n_per_label: int = 5, seed: int = 42):
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={"sotif_label": "auto_sotif_label"})

    parts = []
    for label in sorted(df["auto_sotif_label"].unique()):
        subset = df[df["auto_sotif_label"] == label]
        take = min(n_per_label, len(subset))
        parts.append(subset.sample(n=take, random_state=seed))

    audit = pd.concat(parts, ignore_index=True)
    audit["expert_sotif_label"] = ""
    audit["reviewer_notes"] = ""

    available = [c for c in REVIEW_COLUMNS if c in audit.columns]
    audit = audit[available]
    out_csv = OUTPUT_DIR / "label_audit_samples.csv"
    audit.to_csv(out_csv, index=False)

    readme = OUTPUT_DIR / "README.txt"
    readme.write_text(
        "Label audit instructions\n"
        "========================\n"
        "1. Open label_audit_samples.csv.\n"
        "2. Fill expert_sotif_label with one of: nominal, unknown_safe, unknown_unsafe, known_unsafe.\n"
        "3. Save as expert_labels.csv in this folder.\n"
        "4. Run: python code/compute_label_agreement.py\n"
    )
    print(f"Exported {len(audit)} samples to {out_csv}")
    print(f"Instructions: {readme}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-label", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    export_audit_set(args.n_per_label, args.seed)
