# BridgeDBM Provenance, Source Licenses, and Annotation Protocol (`SOURCES.md`)

This document details the multi-source provenance audit, scene-cluster deduplication and partitioning statistics, annotation definitions, and licensing terms for the **BridgeDBM** benchmark dataset (*BridgeDBM: A Large-Scale Benchmark and Multi-Scale Framework for Bridge Damage Detection and Segmentation*).

Accompanying split audit manifests in this repository:
- `split_audit/cluster_split_manifest.csv`
- `split_audit/dedup_split_summary.json`

---

## 1. Benchmark Summary & Scene-Cluster Partitioning

| Subset | Task | Unified Categories | Total Images | Scene Clusters | Train / Val / Test Images | Total Instances |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **DBM-Con** | Detection | `Crack`, `Peeling`, `Corrosion`, `Hole` | 33,322 | 32,604 | 26,657 / 3,333 / 3,332 | 152,499 |
| **DBM-Stl** | Detection | `Failure`, `Peeling`, `Corrosion` | 1,344 | 1,332 | 1,076 / 134 / 134 | 5,291 |
| **DBM-Comp** | Detection | `Normal`, `Loose`, `Missing`, `Rust`, `Broken cable` | 4,342 | 3,813 | 3,474 / 434 / 434 | 23,783 |
| **DBM-Conseg** | Instance Seg. | `Crack`, `Efflorescence`, `Peeling`, `Exposed rebar`, `Hole` | 5,426 | 5,362 | 4,340 / 543 / 543 | 22,174 |
| **DBM-Stlseg** | Instance Seg. | `Fair`, `Poor`, `Severe` | 939 | 939 | 751 / 94 / 94 | 5,027 |
| **Total** | — | **20 categories** | **45,373** | **44,050** | **36,298 / 4,538 / 4,537** | **208,774** |

- **Cross-Task Shared Scenes**: `DBM-Con` and `DBM-Conseg` share 4,349 common-source scene images, and `DBM-Stl` and `DBM-Stlseg` share 926 common-source scene images (approximately **40,098** distinct underlying scene images). All matched images across paired detection and segmentation subsets are assigned to the same split.
- **Deduplication & Clustering**: Exact duplicates (checksums), flipped copies (`h-`, `v-`, `_flip`), repeated exports, and consecutive/near-duplicate frames (flip-invariant 256-bit `dHash` + grayscale thumbnail MAE) were deduplicated and grouped into scene clusters prior to the ~8:1:1 train/val/test split.

---

## 2. Multi-Source Provenance Audit

BridgeDBM integrates **(a) multi-altitude, multi-view UAV inspection imagery and close-range photographs acquired by our research group and collaborating institutions**, **(b) fixed-camera monitoring frames**, and **(c) re-curated imagery overlapping with public structural and surface-crack datasets**.

A quantitative provenance audit across all subsets was performed using flip-invariant perceptual hashing and 32×32 grayscale pixel-wise mean absolute error (`MAE < 6.0`):

- **`DBM-Con`** (33,322 images): Collaborating-institution concrete bridge inspection archives combined with imagery sharing sources with public benchmarks including:
  - `dacl10k` (Flotzinger et al., *WACV* 2024; **CC BY-NC 4.0**),
  - `GYU-DET` (Li et al., *Scientific Data* 2025),
  - `CrackForest` (Shi et al., *IEEE TITS* 2016),
  - `DeepCrack` (Zou et al., *IEEE TIP* 2019),
  - `CRACK500` (Yang et al., *IEEE TITS* 2020),
  - as well as supplementary crack collections (`cracktree200`, `GAPS384`, `AEL`, `Steelcrack`, `RDD`, and tunnel crack records).
- **`DBM-Conseg`** (5,426 images): Multi-class concrete pixel-level instance segmentation archives covering `Crack`, `Efflorescence`, `Peeling`, `Exposed rebar`, and `Hole`.
- **`DBM-Comp`** (4,342 images): Multi-angle bolt and stay-cable inspection imagery combined with fixed-camera monitoring frames (all consecutive frames from the same IP-camera sequence are grouped into a single training scene cluster with zero validation/test overlap).
- **`DBM-Stl` & `DBM-Stlseg`** (1,344 / 939 images): Steel bridge coating defect and corrosion severity datasets aligned in provenance with:
  - **Corrosion Condition Rating Database** (Ameli & Landis, *UMaine Digital Commons* 2023, https://digitalcommons.library.umaine.edu/student_work/30/),
  - **Corrosion Condition State Dataset** (Bianchi & Hebdon, *J. Comput. Civ. Eng.* 2022; DOI: `10.7294/16624663.v2`, **CC0 1.0**).
- **Independent Field Test — Nanjing Fourth Yangtze River Bridge**: 7 annotated DJI M4E UAV images (resolutions 5,280×3,956 and 4,096×3,072 pixels; 144 ground-truth instances across steel, component, and concrete categories; `MAE ≥ 10.19` against all BridgeDBM images, zero training overlap).

---

## 3. Annotation Protocol & Unified Class Definitions

- **Unified Class Naming**:
  - `Peeling` is used uniformly across `DBM-Con`, `DBM-Stl`, and `DBM-Conseg`.
  - `Broken cable` is used uniformly in `DBM-Comp`.
- **Concrete `Corrosion` (`DBM-Con`) vs. `Exposed rebar` (`DBM-Conseg`)**: In `DBM-Con`, `Corrosion` denotes visible rust stains and rust-water streaks on concrete surfaces. In `DBM-Conseg`, `Exposed rebar` is polygon-annotated strictly along visible steel bar contours, while `Efflorescence` is delineated as an independent class.
- **Steel Corrosion Grading (`DBM-Stlseg`)**: Following visual component condition descriptions in AASHTO/BIRM and steel bridge corrosion grading studies (Bianchi & Hebdon, 2022; Ameli & Landis, 2023):
  - `Fair` (CS2): Sporadic rust spots or slight bleed-through rust.
  - `Poor` (CS3): Localized coating breakdown accompanied by laminar rust or pitting.
  - `Severe` (CS4): Widespread delamination, flaking rust layers, or noticeable section loss.
- **Suspected `Loose` Bolt (`DBM-Comp`)**: Annotated from visible 2D cues—a clear gap between the nut and washer, misaligned witness marks, or noticeably longer exposed thread length relative to adjacent bolts. Actual bolt preload requires on-site physical verification.
- **Quality Control**: Category names were unified across sources, bounding boxes and instance polygons were verified against visible boundaries (with separate polygons for overlapping peeling and exposed rebar), and empty boxes, invalid polygons, and duplicate annotations were removed.

---

## 4. Licensing & Redistribution Terms

- **Source Code, Model Configs, Dataset YAMLs, Split Manifests, and Scripts**: Released under the **Apache License 2.0** (`https://github.com/BridgeVLM-Lab/DBM-VLM`).
- **Pretrained Model Weights (`weights/*.pt`)**: Released for academic research and reproducibility alongside SHA-256 checksums (`SHA256SUMS.txt`).
- **Kaggle Datasets (`data_DBM` and `data_DBMseg`)**: Hosted under the license **`Other (specified in description)`**, referencing this `SOURCES.md` file. Because constituent public sources carry distinct upstream licenses (including **CC BY-NC 4.0** for `dacl10k`), users must comply with all upstream license terms and restrict dataset usage to **non-commercial academic research** unless separate permission is obtained from the respective upstream rights holders.
