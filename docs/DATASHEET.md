# Datasheet — SOTIF Non-Circular nuScenes Edge-Case Benchmark

Following *Datasheets for Datasets* (Gebru et al., 2021). This benchmark consists of **derived labels and features** computed deterministically from the public nuScenes `v1.0-trainval` metadata, plus reference detector/evaluation code. It does **not** redistribute nuScenes raw sensor data.

## Motivation
- **Purpose.** Provide a *non-circular*, full-scale, scene-disjoint benchmark for evaluating unsupervised anomaly detectors as SOTIF (ISO 21448) triggering-condition / edge-case miners, and to expose two evaluation pitfalls (label circularity; intra-scene leakage).
- **Created by.** A. Mahmoud (Oakland University).
- **Funding.** No external funding.

## Composition
- **Instances.** One instance = one nuScenes keyframe *clip* (sample) with its ego pose and annotated objects. Total **34,149 clips** across **850 scenes** (Boston: 18,785; Singapore: 15,364).
- **Label.** Binary `rare_event` = clip contains ≥1 rare, safety-critical entity from a fixed a-priori set: `animal`, `human.pedestrian.child`, `human.pedestrian.wheelchair`, `human.pedestrian.stroller`, `human.pedestrian.personal_mobility`, `human.pedestrian.police_officer`, `vehicle.emergency.ambulance`, `vehicle.emergency.police`, `movable_object.debris`. Positive rate **15.8%** (5,388 clips, 230 scenes). Construction workers/vehicles are deliberately **excluded** (≈37% prevalence → common ODD condition, not an edge case).
- **Features.**
  - *Base (15):* ego kinematics (velocity, accel, jerk, yaw), object-density counts, nearest-object distance, time-of-day, scene-context flags (night, rain, jaywalker, difficult lighting, construction, high-pedestrian).
  - *Rich (+11):* category-agnostic geometry/motion of surrounding objects (annotation count; min/mean/std range; fraction within 10 m / 20 m; mean/std footprint area; mean LiDAR points; fraction moving; bearing spread). **No feature encodes object category** → label is non-circular.
  - *Grouping/metadata:* `scene_token`, `sample_token`, `city`, `is_boston` (for scene-disjoint CV and domain-shift diagnostics).
- **Missing values.** None in derived features (all computable from metadata).
- **Splits.** No fixed split is shipped; evaluation uses **scene-grouped k-fold CV** (10-fold; 5-fold for the domain-adversarial study). A pooled split is provided only to demonstrate the inflation pitfall.

## Collection process
- Derived from nuScenes `v1.0-trainval` metadata via released scripts (`build_noncircular_dataset.py`, `build_rich_features.py`). No new human data collection; no crowdsourcing. The nuScenes annotations are the upstream human-labeled source.

## Preprocessing / cleaning / labeling
- Features standardized (per-fold `StandardScaler`) inside the evaluation harness. Labels derived by membership test over the fixed rare-category set. Fully reproducible; scripts are released.

## Uses
- **Intended.** Benchmarking anomaly/OOD detectors under honest (scene-disjoint, non-circular) conditions; studying evaluation validity for SOTIF edge-case mining; ablations over feature sets and supervision.
- **Extensible.** New labels (e.g., near-miss kinematics from an independent source) and new features (sensor/perception embeddings) can be dropped in; the harness is label- and feature-agnostic.
- **Not for.** Certifying a deployed detector; the benchmark measures relative validity, not production readiness. Results are specific to ego-centric metadata features on nuScenes and should not be over-generalized.

## Distribution
- **Contents released.** Derived label/feature tables (`data/processed/nuscenes_features_v2.csv`, `v3.csv`), results JSONs, detector + evaluation code, figure scripts, this datasheet, and the paper. Raw nuScenes sensor data is **not** redistributed.
- **Hosting.** Public repository: https://github.com/amrsalah992-gif/sotif-nuscenes-benchmark
- **License.** Code: MIT. Derived labels/features: CC BY 4.0. Upstream nuScenes data remains under its own non-commercial terms; users must obtain nuScenes separately to recompute or extend features.

## Maintenance
- **Maintainers.** The author.
- **Updates.** Issue tracker; versioned releases keyed to nuScenes metadata revisions and dependency updates.
- **Contributions.** External labels/detectors welcome via pull request; provenance and license of any contributed labels must be stated.
