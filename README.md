# BridgeDBM & DBM-VLM

This repository is the official public release for **BridgeDBM** and related bridge inspection projects from **BridgeVLM-Lab**, providing the source code, model architecture configurations, standardized dataset YAMLs, scene-cluster split manifests, provenance documentation, evaluation tables, and pretrained weights.

> **Paper:** *BridgeDBM: A Large-Scale Benchmark and Multi-Scale Framework for Bridge Damage Detection and Segmentation*  
> **Preprint Disclosure:** An earlier version of this study was posted as a preprint (DOI: [10.31224/7511](https://doi.org/10.31224/7511)).

---

## Overview

**BridgeDBM** is a multi-source, macro–micro hierarchical benchmark dataset for UAV-oriented bridge damage detection and instance segmentation across concrete structures, steel structures, bolts, and cables. After deduplication and scene-cluster partitioning, BridgeDBM comprises **45,373 task-level images** (**44,050 scene clusters**; ~40,098 distinct underlying scene images across paired tasks) and **208,774 annotated instances** spanning **5 subsets and 20 unified categories**.

On this benchmark, we introduce the **DBM (Detection Bridge Model)** series (`DBM-s` and `DBM-s-seg`), built upon YOLOv12-s with:
- **Dynamic Alignment Fusion (DAF)** for top-down cross-scale spatial alignment (`P4`, `P3`, `P2`; no DAF at `P5`);
- **Dynamic P2 Head** extending prediction to stride-4 (`160×160`) with lightweight channel and spatial dual gating;
- **Adaptive Scale-aware Loss ($L_{\text{scale}}$)** combining exponential area weighting with area-modulated CIoU and NWD;
- **Detection-Prior-Driven Transfer Learning** with multi-scale feature consistency constraints ($L_{\text{consist}}$) for instance segmentation.

---

## Public Dataset & Resource Links

| Resource | Task / Content | License | Link |
| :--- | :--- | :--- | :--- |
| **`data_DBM`** | Detection subsets (`DBM-Con`, `DBM-Stl`, `DBM-Comp`) | Other (see `SOURCES.md`, non-commercial academic) | [Kaggle](https://www.kaggle.com/datasets/zjw1176380908/data-dbm) |
| **`data_DBMseg`** | Instance segmentation subsets (`DBM-Conseg`, `DBM-Stlseg`) | Other (see `SOURCES.md`, non-commercial academic) | [Kaggle](https://www.kaggle.com/datasets/zjw1176380908/data-dbmseg) |
| **`BridgeVLM`** | Vision-language bridge inspection resources | See dataset page | [Kaggle](https://www.kaggle.com/datasets/zjw1176380908/bridgevlm) |

*(Detailed upstream provenance, source attribution, and licensing terms are documented in [SOURCES.md](SOURCES.md).)*

---

## Repository Structure

```text
DBM-VLM/
├── LICENSE                      # Apache-2.0 license (applies to code, configs, scripts)
├── NOTICE                       # Attribution notice
├── README.md                    # Project overview and usage guide
├── SOURCES.md                   # Multi-source provenance audit, licenses, and annotation protocol
├── SHA256SUMS.txt               # SHA-256 checksums for released pretrained weights
├── code/
│   ├── dbm_modules/             # Core DBM implementations (DAF, Dynamic P2 Head, L_scale, L_consist, trainers)
│   ├── scripts_train/           # Main, ablation, cross-architecture, and multi-seed training scripts
│   ├── scripts_eval/            # Test evaluation, speed/VRAM benchmarking, and field evaluation scripts
│   └── scripts_plot/            # Publication figure generation scripts
├── configs/                     # Model architecture YAMLs (DBM, DBM-seg, DAF, P2, P2Dy, FaPN)
├── yaml/                        # Standardized dataset YAML configs (unified Peeling & Broken cable labels)
├── split_audit/
│   ├── cluster_split_manifest.csv
│   ├── dedup_split_summary.json
│   └── README.md
├── tables/                      # Reproducible CSV evaluation tables (3-seed stats, bootstrap CIs, per-class, scale, speed)
├── weights/                     # Pretrained DBM-s / DBM-s-seg and YOLOv12-s baseline checkpoints (seed=42)
├── VLM/                         # BridgeVLM project description and entry point
└── Route-Planning/              # Separate UAV route-planning module
```

---

## Benchmark Summary

| Subset | Tier & Task | Images (Clusters) | Train / Val / Test | Instances |
| :--- | :--- | :---: | :---: | :---: |
| `DBM-Con` | Macro Detection (Concrete) | 33,322 (32,604) | 26,657 / 3,333 / 3,332 | 152,499 |
| `DBM-Conseg` | Macro Instance Seg. (Concrete) | 5,426 (5,362) | 4,340 / 543 / 543 | 22,174 |
| `DBM-Stl` | Macro Detection (Steel) | 1,344 (1,332) | 1,076 / 134 / 134 | 5,291 |
| `DBM-Stlseg` | Macro Instance Seg. (Steel) | 939 (939) | 751 / 94 / 94 | 5,027 |
| `DBM-Comp` | Micro Detection (Bolts & Cables) | 4,342 (3,813) | 3,474 / 434 / 434 | 23,783 |
| **Total** | **5 Subsets / 20 Categories** | **45,373 (44,050)** | **36,298 / 4,538 / 4,537** | **208,774** |

---

## Getting Started

### 1. Environment

Verified environment used in the paper:
- **GPU:** NVIDIA GeForce RTX 5080 Laptop GPU (16 GB)
- **Software:** Python `3.12.10`, PyTorch `2.11.0+cu128`, CUDA `12.8`, Ultralytics `8.3.241`

### 2. Clone & Prepare Datasets

```bash
git clone https://github.com/BridgeVLM-Lab/DBM-VLM.git
cd DBM-VLM
```

Download `data_DBM` and `data_DBMseg` from Kaggle and extract the five subsets under `./data/` matching the paths in `yaml/*.yaml`. Verify checkpoint integrity with `SHA256SUMS.txt`.

### 3. Integrate DBM Modules & Evaluate

The custom modules in `code/dbm_modules/` (`block_modules.py`, `loss_utils.py`, `tasks_nn.py`, `torch_utils_utils.py`, `train_detect.py`, `train_segment.py`) implement DAF, Dynamic P2 Head, Adaptive Scale-aware Loss ($L_{\text{scale}}$), and feature consistency training ($L_{\text{consist}}$) on top of Ultralytics `8.3.241`.

Example test-set evaluation (after installing the modified Ultralytics package):

```bash
yolo val model=weights/DBM-Conseg_dbms_ours_s42_best.pt data=yaml/DBM-Conseg.yaml split=test imgsz=640
```

---

## Related Projects in This Repository

- **BridgeVLM** ([VLM/README.md](VLM/README.md)): Vision-language reasoning for defect-to-component attribution and standards-constrained inspection report generation.
- **Route-Planning** (`Route-Planning/`): Independent UAV inspection path-planning module.

---

## License

- **Code, Model Configs, YAMLs, Split Audit Manifests, and Scripts:** Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 BridgeVLM-Lab. See [NOTICE](NOTICE).
- **Datasets (`data_DBM`, `data_DBMseg`):** Governed by [SOURCES.md](SOURCES.md) (`Other (specified in description)` on Kaggle; composite upstream licenses including CC BY-NC 4.0; for non-commercial academic research use).
