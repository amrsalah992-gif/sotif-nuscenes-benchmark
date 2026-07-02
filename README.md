# SOTIF Non-Circular nuScenes Edge-Case Benchmark

**Repository:** https://github.com/amrsalah992-gif/sotif-nuscenes-benchmark

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-green.svg)](LICENSE-DATA)

Reproducible benchmark for evaluating unsupervised anomaly detectors as **SOTIF (ISO 21448) triggering-condition miners**, with non-circular labels and scene-disjoint evaluation on full nuScenes (850 scenes, 34,149 clips).

**Paper:** Mahmoud, A. *When Does Unsupervised Anomaly Detection Surface Safety-Relevant Edge Cases?* Under review, DMLR.

## Quick start (use precomputed features)

Derived labels and features are included in `data/processed/`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Reproduce main tables from cached results (~seconds)
python code/run_noncircular_experiments.py   # reads nuscenes_features_v3.csv
python code/make_paper_figures.py
```

Precomputed metrics: `results/*.json`. Paper figures: `figures/*.png`.

## Rebuild from nuScenes metadata

Obtain nuScenes `v1.0-trainval` **metadata** from [nuscenes.org](https://www.nuscenes.org) and place under `data/nuscenes/` (see `code/extract_nuscenes_features.py` for expected layout), then:

```bash
python code/build_noncircular_dataset.py
python code/build_rich_features.py
python code/run_noncircular_experiments.py
```

Deep models (Python 3.12 + PyTorch 2.2.2):

```bash
python3.12 -m venv .venv_torch && source .venv_torch/bin/activate
pip install -r requirements-torch.txt
OMP_NUM_THREADS=1 python code/run_torch_deep.py
python code/run_domain_adversarial.py
```

## Contents

| Path | Description |
|------|-------------|
| `data/processed/nuscenes_features_v2.csv` | Non-circular labels + base features |
| `data/processed/nuscenes_features_v3.csv` | + rich geometry/motion features |
| `results/*.json` | All paper metrics (bootstrap CIs) |
| `code/` | Build, detector, and figure scripts |
| `docs/DATASHEET.md` | Dataset documentation (Gebru et al.) |

## Licenses

- Code: [MIT](LICENSE)
- Derived labels/features/results: [CC BY 4.0](LICENSE-DATA)
- Upstream nuScenes: obtain separately under [nuScenes terms](https://www.nuscenes.org/nuscenes#terms-of-use)
