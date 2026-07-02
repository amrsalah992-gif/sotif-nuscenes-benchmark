#!/usr/bin/env python3
"""Compute Cohen's kappa between auto and expert SOTIF labels."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERT_PATH = PROJECT_ROOT / "docs/label_audit/expert_labels.csv"


def main():
    if not EXPERT_PATH.exists():
        print(f"Missing {EXPERT_PATH}")
        print("Copy label_audit_samples.csv to expert_labels.csv, fill expert_sotif_label, then re-run.")
        return

    df = pd.read_csv(EXPERT_PATH)
    if df["expert_sotif_label"].astype(str).str.strip().eq("").all():
        print("expert_sotif_label column is empty. Complete the review first.")
        return

    mask = df["expert_sotif_label"].astype(str).str.strip().ne("")
    auto = df.loc[mask, "auto_sotif_label"]
    expert = df.loc[mask, "expert_sotif_label"]
    kappa = cohen_kappa_score(auto, expert)
    print(f"Cohen's kappa (auto vs expert): {kappa:.3f}")
    print(classification_report(expert, auto, zero_division=0))


if __name__ == "__main__":
    main()
