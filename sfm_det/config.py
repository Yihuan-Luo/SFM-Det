"""Configuration schema for dual-stream RGB-infrared aerial object detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml


DEFAULT_DCT_LOW: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
DEFAULT_DCT_HIGH: Tuple[Tuple[int, int], ...] = ((0, 2), (2, 0), (1, 2), (2, 1), (2, 2))


@dataclass
class BackboneConfig:
    """Dual-stream or RGB-only backbone configuration."""

    arch: str = "mobile_mamba"  # "mobile_mamba" | "resnet18"
    pretrained_path: Optional[str] = None  # optional single-stream checkpoint
    ir_init_from_rgb_mean: bool = True
    out_channels: Tuple[int, int, int] = (128, 256, 512)
    proj_dim: int = 256
    strides: Tuple[int, int, int] = (8, 16, 32)
    rgb_only: bool = False


@dataclass
class MSMConfig:
    """Multi-Scale Mamba Network (MSM-Net) configuration."""

    enabled: bool = True
    variant: str = "multi_scale"  # "multi_scale" | "single_scale" | "dwconv"
    num_branches: int = 4
    scale_factors: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    d_state: int = 16
    channels: int = 256


@dataclass
class FACAConfig:
    """Frequency-Aware Cross-modal Aggregator (FACA) configuration."""

    enabled: bool = True
    fusion_mode: str = "full"  # "full" | "concat" | "spatial_only" | "freq_only"
    descriptor_type: str = "dct"  # "dct" | "se" | "eca"
    num_dct_bases: int = 9  # 1, 3, 5, 7, 9, 11
    dct_low_freqs: Tuple[Tuple[int, int], ...] = DEFAULT_DCT_LOW
    dct_high_freqs: Tuple[Tuple[int, int], ...] = DEFAULT_DCT_HIGH
    max_offset_cells: float = 4.0
    lambda_vis: float = 0.5
    lambda_ir: float = 0.5
    kv_pool_stride: int = 4
    gate_floor: Optional[float] = None  # e.g., 0.35 for inference-time night fallback


@dataclass
class CCFFConfig:
    """Cross-Scale Complementary Feature Fusion (CCFF) configuration."""

    enabled: bool = True
    channels: int = 256


@dataclass
class DecoderConfig:
    """Query decoder configuration."""

    decoder_type: str = "separable_dynamic"  # "separable_dynamic" | "rtdetr_deformable"
    num_queries: int = 300
    num_layers: int = 6
    hidden_dim: int = 256
    num_heads: int = 8
    ffn_dim: int = 1024
    window_size: int = 7  # K_w = 7x7 local support
    num_classes: int = 5
    use_cuda_graph: bool = False


@dataclass
class LossConfig:
    """Detection and cross-modal regularization objective configuration."""

    # Hungarian matching & base detection loss
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    lambda_cls: float = 2.0
    lambda_l1: float = 5.0
    lambda_giou: float = 2.0
    aux_decoder_weight: float = 1.0  # lambda_t = 1.0 for t = 1..5

    # Cross-modal alignment loss L_align
    enable_align: bool = True
    align_scope: str = "foreground"  # "foreground" | "all" | "none"
    detach_reliability: bool = True
    uniform_align_weight: bool = False
    lambda_align_max: float = 0.5
    align_warmup_epochs: int = 5
    align_ramp_end_epoch: int = 15
    huber_delta: float = 0.1
    align_eps: float = 1e-6

    # Frequency regularization loss L_freq
    enable_freq: bool = True
    lambda_freq_max: float = 0.2
    freq_warmup_epochs: int = 5
    freq_ramp_end_epoch: int = 15
    lambda_div: float = 0.5
    freq_margin: float = 0.25

    # Reliability supervision loss L_rel
    enable_rel: bool = True
    lambda_rel: float = 0.25


@dataclass
class TrainConfig:
    """Training, optimization, and augmentation configuration."""

    input_width: int = 640
    input_height: int = 512
    epochs: int = 50
    batch_size: int = 16
    optimizer: str = "adamw"
    lr_fusion_decoder: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    lr_schedule: str = "cosine"
    warmup_epochs: int = 3
    min_lr: float = 1e-6
    hflip_prob: float = 0.5
    scale_jitter: Tuple[float, float] = (0.8, 1.2)
    rgb_photometric_jitter: bool = True
    modality_dropout: float = 0.0
    seeds: Tuple[int, ...] = (42,)
    val_metric: str = "AP50:95"
    amp_fp16: bool = True
    grad_clip: float = 0.1


@dataclass
class SFMConfig:
    """Top-level configuration aggregating all detector and training settings."""

    name: str = "sfm_full"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    msm: MSMConfig = field(default_factory=MSMConfig)
    faca: FACAConfig = field(default_factory=FACAConfig)
    ccff: CCFFConfig = field(default_factory=CCFFConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SFMConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        def _build(dc_cls, key):
            sub = raw.get(key, {}) or {}
            # Convert lists to tuples where dataclass expects tuples
            converted = {}
            for k, v in sub.items():
                if isinstance(v, list):
                    if v and isinstance(v[0], list):
                        converted[k] = tuple(tuple(x) for x in v)
                    else:
                        converted[k] = tuple(v)
                else:
                    converted[k] = v
            return dc_cls(**converted)

        return cls(
            name=raw.get("name", Path(path).stem),
            backbone=_build(BackboneConfig, "backbone"),
            msm=_build(MSMConfig, "msm"),
            faca=_build(FACAConfig, "faca"),
            ccff=_build(CCFFConfig, "ccff"),
            decoder=_build(DecoderConfig, "decoder"),
            loss=_build(LossConfig, "loss"),
            train=_build(TrainConfig, "train"),
        )

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    def apply_overrides(self, overrides: List[str]) -> None:
        """Apply command-line overrides such as ``faca.num_dct_bases=5``."""
        for item in overrides or []:
            key, value = item.split("=", 1)
            section, field_name = key.split(".", 1)
            target = getattr(self, section)
            current = getattr(target, field_name)
            parsed: Any = yaml.safe_load(value)
            if isinstance(current, tuple) and isinstance(parsed, list):
                parsed = tuple(parsed)
            setattr(target, field_name, parsed)
