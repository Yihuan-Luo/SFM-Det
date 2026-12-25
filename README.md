# SFM-Det: Coordinated Scale and Frequency Modeling for RGB-Infrared Aerial Object Detection

SFM-Det is a PyTorch implementation of a paired RGB-infrared aerial object detector. Each modality is processed by a MobileMamba-style stream; a Multi-Scale Mamba Network (**MSM-Net**) builds context within each stream; a Frequency-Aware Cross-modal Aggregator (**FACA**) fuses the two streams at matched pyramid levels; Cross-Scale Complementary Feature Fusion (**CCFF**) exchanges information across levels; and a separable dynamic query decoder predicts classes and boxes.

The separable dynamic decoder is adapted from Hu *et al.*, "Universal Image Segmentation With Efficiency" (IEEE TPAMI, 2025). The multimodal data and training utilities under `ultralytics/` come from a multimodal fork of [Ultralytics](https://github.com/ultralytics/ultralytics).

> **Status.** The repository contains the model, the training objective, the sensor-perturbation tests, and the evaluation code. Trained checkpoints and evaluation logs are not included.

---

## Components

| Component | File | Notes |
| :--- | :--- | :--- |
| Dual MobileMamba-style streams | `sfm_det/backbones/mobile_mamba.py` | Outputs P3-P5 (strides 8/16/32), projected to C = 256. SA-Mamba blocks in the two low-resolution stages. Separate weights per modality. |
| Selective scan (SS2D) and SA-Mamba block | `sfm_det/modules/ssm_2d.py` | Four-directional scan. Uses the fused `mamba_ssm` CUDA kernel when installed, otherwise an exact parallel PyTorch implementation. |
| MSM-Net | `sfm_det/modules/msm_net.py` | K = 4 channel groups at scales {1, 1/2, 1/4, 1/8}, d_state = 16, channel-spatial attention, outer residual. Width-matched `single_scale` and `dwconv` variants. |
| FACA | `sfm_det/modules/faca.py` | Learned backward offsets capped at 4 cells, agreement gate r_l, 9 DCT bases, spatial gate, bidirectional cross-attention, IR-validity flag `v_ir`. Ablation modes `concat`, `spatial_only`, `freq_only`. |
| CCFF | `sfm_det/modules/ccff.py` | One top-down and one bottom-up FSCF pass. |
| Decoders | `sfm_det/modules/sep_dynamic_decoder.py` | Separable dynamic decoder (N_q = 300, 6 layers, 7x7 local window) and an RT-DETR-style deformable decoder. |
| Objective | `sfm_det/losses/` | Hungarian matching, focal + L1 + GIoU, auxiliary decoder losses, foreground alignment `L_align`, frequency regularizer `L_freq`, reliability loss `L_rel`. |
| Perturbations | `sfm_det/data/perturbations.py` | RGB dimming, IR noise, IR shifts of 2 and 4 P3 cells, cross-scene IR, IR absent (zero input or validity flag). |

## Configurations

| File | Description |
| :--- | :--- |
| `configs/models/sfm_full.yaml` | Full detector. |
| `configs/models/paired_rtdetr_concat.yaml` | Paired baseline: two streams, level-wise concatenation, RT-DETR decoder. |
| `configs/models/rtdetr_r18_rgb.yaml` | RGB-only RT-DETR with a ResNet-18 backbone. |
| `configs/models/ablations/stepwise_*.yaml` | Modules added in order: MSM-Net, FACA, CCFF, separable decoder (the full model adds the cross-modal losses). |
| `configs/models/ablations/factorial_*.yaml` | Width-matched replacements of MSM-Net, FACA, and the decoder. |

The number of DCT bases and any other setting can be overridden from the command line, for example `--opts faca.num_dct_bases=5`. The loss weights, learning rates, and schedules in `sfm_full.yaml` are the defaults of this release.

---

## Installation

Python 3.10+ and PyTorch 2.2+ are required.

```bash
pip install -r requirements.txt
pip install -e .
# Optional, Linux + CUDA only: fused selective-scan kernel (much faster than the PyTorch fallback)
pip install mamba-ssm
pytest tests -q
```

## Datasets

| Dataset | Modalities | Labels | Source |
| :--- | :--- | :--- | :--- |
| DroneVehicle | RGB + thermal | Oriented boxes, 5 classes | https://github.com/VisDrone/DroneVehicle |
| RGBTDronePerson | RGB + thermal | Axis-aligned boxes | https://nnnnerd.github.io/RGBTDronePerson/ |
| VEDAI-512 | RGB + IR/NIR | Oriented boxes, 10 predefined folds | https://downloads.greyc.fr/vedai/ |
| VTUAV-det | RGB + thermal | Axis-aligned boxes | https://nnnnerd.github.io/RGBTDronePerson/ |

Each dataset is stored in paired YOLO format under `data/<Dataset>/`:

```text
data/DroneVehicle/
├── images_rgb/{train,val,test}/
├── images_ir/{train,val,test}/
└── labels/{train,val,test}/        # class cx cy w h, normalized
```

VEDAI uses a flat layout (`images_rgb/`, `images_ir/`, `labels/`) plus the official fold lists in `folds/`. Oriented boxes are converted to their minimum enclosing horizontal boxes, and the 100-px border of DroneVehicle images is removed from both views (`sfm_det/data/converters.py`). For datasets without a validation split, `scripts/prepare_datasets.py` creates a fixed 10% hold-out list from the training partition.

---

## Usage

```bash
# Train
python scripts/train.py --config configs/models/sfm_full.yaml --dataset configs/datasets/dronevehicle.yaml --seed 42

# VEDAI: one run per fold, then per-fold evaluation and a paired t-test across folds
python scripts/train.py --config configs/models/sfm_full.yaml --dataset configs/datasets/vedai512.yaml --fold 1
python scripts/eval_vedai_folds.py --config configs/models/sfm_full.yaml \
    --ckpt-pattern "runs/train/sfm_full_seed42_fold{fold:02d}/best.pt" \
    --baseline-config configs/models/paired_rtdetr_concat.yaml \
    --baseline-pattern "runs/train/paired_rtdetr_concat_seed42_fold{fold:02d}/best.pt"

# Ablations, optionally over several seeds
python scripts/run_ablations.py --dataset configs/datasets/dronevehicle.yaml --seeds 42 123 3407

# Test-set evaluation (AP50:95, AP50, AP75, AR100, and AP at every IoU threshold from 0.50 to 0.95)
python scripts/eval_benchmarks.py --config configs/models/sfm_full.yaml \
    --dataset configs/datasets/rgbtdroneperson.yaml --checkpoint runs/train/sfm_full_seed42/best.pt

# Sensor perturbations on a fixed checkpoint
python scripts/eval_perturbations.py --config configs/models/sfm_full.yaml \
    --dataset configs/datasets/dronevehicle.yaml --checkpoint runs/train/sfm_full_seed42/best.pt

# Day/night split, optionally with a constant floor on the agreement gate
python scripts/eval_daynight.py --config configs/models/sfm_full.yaml \
    --dataset configs/datasets/dronevehicle.yaml --checkpoint runs/train/sfm_full_seed42/best.pt --gate-floor 0.35

# FP16 batch-1 latency (CUDA-synchronized; optional CUDA-graph capture of the decoder)
python scripts/benchmark_latency.py --config configs/models/sfm_full.yaml --warmup 100 --iters 1000 --runs 5

# Smoke test without any dataset
python scripts/train.py --config configs/models/sfm_full.yaml --synthetic --epochs 1 --batch-size 2
```

Measured latency depends on the GPU and on whether the fused `mamba_ssm` kernel is installed; the PyTorch fallback of the selective scan is exact but considerably slower.

---

## License

AGPL-3.0, following the Ultralytics code this repository builds on. See `LICENSE`.
