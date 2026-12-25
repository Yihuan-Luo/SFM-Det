# SFM-RGBIR-Det: Coordinated Scale and Frequency Modeling for RGB-Infrared Aerial Object Detection

`SFM-RGBIR-Det` is a modular PyTorch framework for paired RGB–infrared aerial object detection built on top of the multimodal `ultralytics` (`RTDETRMM`) codebase. It integrates dual MobileMamba-style feature streams, Multi-Scale Mamba Network (**MSM-Net**), Frequency-Aware Cross-modal Aggregator (**FACA**), Cross-Scale Complementary Feature Fusion (**CCFF**), and a **Separable Dynamic Query Decoder** with CUDA Graph support.

---

## Key Features

- **Dual MobileMamba-Style Streams (`sfm_det/backbones/mobile_mamba.py`)**: Extracts modality-specific multi-scale pyramids $\{P_3, P_4, P_5\}$ at strides $\{8, 16, 32\}$ with channel width $C=256$. The single-channel infrared stem is initialized by averaging RGB first-layer weights across channels.
- **Multi-Scale Mamba Network — MSM-Net (`sfm_det/modules/msm_net.py`)**: Splits projected channels into $K=4$ partitions processed at spatial scales $\{1, \tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}\}$ with Selective-Attention Mamba (`SA-Mamba`, $d_{\text{state}}=16$) blocks, channel–spatial recalibration, and an outer residual shortcut. Includes width-matched single-scale scan and local depthwise convolution controls.
- **Frequency-Aware Cross-modal Aggregator — FACA (`sfm_det/modules/faca.py`)**:
  - Learned backward bilinear spatial offsets $\Delta_l$ capped at 4 feature cells and local agreement gate $r_l \in [0,1]$.
  - Fixed 2D DCT channel descriptors ($|\Omega|=9$: $\Omega_L=\{(0,0),(0,1),(1,0),(1,1)\}$, $\Omega_H=\{(0,2),(2,0),(1,2),(2,1),(2,2)\}$), with configurable basis counts $|\Omega|\in\{1,3,5,7,9,11\}$ as well as SE and ECA descriptor controls.
  - Reduced-resolution bidirectional cross-attention and residual fusion ($\lambda_{\text{vis}}=\lambda_{\text{ir}}=0.5$).
  - Explicit binary modality-validity flag $v_{\text{ir}} \in \{0,1\}$ for clean visible-only fallback when the infrared stream is unavailable, plus optional inference-time gate flooring $\max(r_l, \tau_{\text{floor}})$.
- **Cross-Scale Complementary Feature Fusion — CCFF (`sfm_det/modules/ccff.py`)**: Top-down and bottom-up FSCF pyramid passes with explicit level residuals.
- **Separable Dynamic Query Decoder (`sfm_det/modules/sep_dynamic_decoder.py`)**: Six-layer dynamic decoder ($N_q=300$, local window $K_w=7\times 7$) with optional PyTorch CUDA Graph capture and a matched sparse deformable decoder control.
- **Reliability-Weighted Cross-Modal Objective (`sfm_det/losses/`)**: Hungarian bipartite matching ($\lambda_{\text{cls}}=2.0, \lambda_1=5.0, \lambda_{\text{giou}}=2.0$), Focal ($\gamma=2.0, \alpha=0.25$) + L1 + GIoU + auxiliary decoder losses ($\lambda_t=1.0$), foreground alignment $\mathcal{L}_{\text{align}}$ (center-inside-or-boundary rule with tiny-target nearest-cell fallback, stop-gradient on $r_l$ and $s_{\text{obj}}$, Huber $\delta=0.1, \epsilon=10^{-6}$), spectral margin regularization $\mathcal{L}_{\text{freq}}$ ($\lambda_{\text{div}}=0.5, m=0.25$), and reliability BCE $\mathcal{L}_{\text{rel}}$ ($\lambda_r=0.25$) with warm-up scheduling.

---

## Repository Structure

```text
SFM-RGBIR-Det/
├── sfm_det/
│   ├── config.py                     # Unified dataclass configuration & YAML loader
│   ├── backbones/                    # Dual MobileMamba & ResNet-18 RGB-only streams
│   ├── modules/                      # SS2D/SA-Mamba, MSM-Net, DCT/SE/ECA, FACA, CCFF, Decoders
│   ├── models/                       # SFMDetector & factory builder
│   ├── losses/                       # HungarianMatcher, DetectionLoss, CrossModalLosses, SFMCriterion
│   ├── data/                         # Paired transforms, sensor perturbations, converters, datasets
│   ├── engine/                       # Trainer, COCO/IoU/t-test evaluator, FP16 latency profiler
│   └── utils/                        # Box geometry & deterministic seeding
├── ultralytics/                      # Multimodal Ultralytics (RTDETRMM) baseline & fusion bridge
├── configs/
│   ├── datasets/                     # DroneVehicle, RGBTDronePerson, VEDAI-512, VTUAV-det
│   └── models/                       # Full model, paired concat, RGB-only, and 12 ablation YAMLs
├── scripts/                          # Training, 3-seed ablations, evaluation, perturbations, day/night, latency
├── results/                          # Tabulated benchmark summary CSVs (live training logs are written to runs/)
└── tests/                            # Unit and integration tests (pytest)
```

---

## Installation

Python 3.10+ and PyTorch 2.2+ (CUDA 12.1 recommended) are required:

```bash
pip install -r requirements.txt
pip install -e .
```

Verify the installation with the test suite:

```bash
pytest tests -v
```

---

## Public Datasets & Preparation

Download the four public aerial RGB–infrared benchmarks from their official sources:

| Dataset | Modalities | Native Labels | Official Download Link |
| :--- | :--- | :--- | :--- |
| **DroneVehicle** | RGB + Thermal | OBB (5 vehicle classes) | https://github.com/VisDrone/DroneVehicle |
| **RGBTDronePerson** | RGB + Thermal | AABB (3 person-centric classes) | https://nnnnerd.github.io/RGBTDronePerson/ |
| **VEDAI-512** | RGB + IR/NIR | OBB (9 aerial classes, 10 folds) | https://downloads.greyc.fr/vedai/ |
| **VTUAV-det** | RGB + Thermal | Re-annotated AABB (3 classes) | https://nnnnerd.github.io/RGBTDronePerson/ |

### Expected Directory Layout

Place each prepared dataset under `data/<DatasetName>/` in paired YOLO format:

```text
data/DroneVehicle/
├── images_rgb/{train,val,test}/*.jpg
├── images_ir/{train,val,test}/*.jpg
└── labels/{train,val,test}/*.txt
```

### Preprocessing & Validation Splits

- **DroneVehicle**: Remove the paired 100-px white border and convert oriented boxes to minimum enclosing axis-aligned rectangles using `sfm_det.data.converters.crop_dronevehicle_border` and `obb_to_aabb`. Checkpoints are selected on the official `val` split (1,469 pairs) and evaluated on `test` (8,980 pairs).
- **RGBTDronePerson & VTUAV-det**: Use the official released partitions and carve a deterministic 10% held-out validation split from the training partition:

```bash
python scripts/prepare_datasets.py \
  --images-dir data/RGBTDronePerson/images_rgb/train \
  --out-json data/RGBTDronePerson/val_split_10pct.json \
  --val-ratio 0.10 --seed 42
```

- **VEDAI-512**: Convert OBB labels to enclosing AABB boxes for each of the ten official folds, hold out 10% of each fold's training set for checkpoint selection, and aggregate across all ten folds by unweighted arithmetic mean.

---

## Training & Multi-Seed Ablations

### Single-Seed Training

```bash
python scripts/train.py \
  --config configs/models/sfm_full.yaml \
  --dataset configs/datasets/dronevehicle.yaml \
  --seed 42
```

Quick smoke test on synthetic RGB–IR pairs (no external dataset required):

```bash
python scripts/train.py --config configs/models/sfm_full.yaml --synthetic --epochs 2 --batch-size 4
```

### Three-Seed Ablation Suite (Seeds 42, 123, 3407)

```bash
python scripts/run_multiseed_ablations.py \
  --dataset configs/datasets/dronevehicle.yaml \
  --seeds 42 123 3407
```

---

## Evaluation, Diagnostics & Latency Profiling

### Benchmark & AP-vs-IoU Evaluation

```bash
python scripts/eval_benchmarks.py \
  --config configs/models/sfm_full.yaml \
  --dataset configs/datasets/rgbtdroneperson.yaml \
  --checkpoint runs/train/sfm_full_seed42/best.pt
```

### Sensor Perturbation Controls (Dimming, Noise, Shifts, Shuffled IR, Zero-IR & Flag Fallback)

```bash
python scripts/eval_perturbations.py \
  --config configs/models/sfm_full.yaml \
  --dataset configs/datasets/dronevehicle.yaml \
  --checkpoint runs/train/sfm_full_seed42/best.pt
```

### Daytime / Nighttime Split & Gate-Flooring Control

```bash
python scripts/eval_daynight.py \
  --config configs/models/sfm_full.yaml \
  --dataset configs/datasets/dronevehicle.yaml \
  --checkpoint runs/train/sfm_full_seed42/best.pt \
  --gate-floor 0.35
```

### Ten-Fold VEDAI-512 Evaluation

```bash
python scripts/run_vedai_10fold.py \
  --config configs/models/sfm_full.yaml \
  --dataset configs/datasets/vedai512.yaml \
  --seed 42
```

### FP16 Forward Latency Benchmark (CUDA Graph vs. Eager Mode)

For full-speed selective scanning on NVIDIA RTX A6000 GPUs, install the optional CUDA `mamba_ssm` kernel (`pip install mamba-ssm`); when `mamba_ssm` is not installed, `SelectiveScan2D` automatically falls back to a pure-PyTorch directional depthwise scan.

```bash
python scripts/benchmark_latency.py \
  --config configs/models/sfm_full.yaml \
  --warmup 100 --iters 1000 --runs 5
```

---

## Experimental Results Summary

Tabulated benchmark summary CSVs are provided in `results/` (live training and evaluation runs write checkpoints and logs to `runs/`):

| Method | DroneVehicle AP50 | RGBTDronePerson AP50 | VEDAI-512 AP50 (10-fold) | VTUAV-det AP50 |
| :--- | :---: | :---: | :---: | :---: |
| Faster R-CNN (R50, paired concat) | 73.8 | 36.4 | 71.9 | 64.8 |
| RT-DETR-R18 (RGB only) | 75.1 | 37.2 | 73.7 | 66.1 |
| Paired RT-DETR + Concat | 76.2 | 39.1 | 75.0 | 68.4 |
| YOLOv13-L (paired concat) | 78.5 | 41.8 | 76.4 | 70.2 |
| QFDet* (retrained, unified evaluator) | – | 46.5 | – | 75.1 |
| **SFM-RGBIR-Det (Full)** | **84.4** | **50.3** | **82.1** | **75.7** |

See `results/` for complete multi-seed summary tables, per-fold VEDAI-512 tables, RGBTDronePerson 10-threshold AP-vs-IoU curves, DCT basis & margin sweeps, daytime/nighttime gate-flooring controls, sensor perturbations, and FP16 latency profiles.

---

## License

This repository builds upon the multimodal `ultralytics` codebase and is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for full terms.
