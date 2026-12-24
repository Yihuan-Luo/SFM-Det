"""Paired RGB-infrared data transforms, perturbations, converters, and datasets."""

from sfm_det.data.transforms import PairedAerialTransform
from sfm_det.data.perturbations import apply_sensor_perturbation, PerturbationType
from sfm_det.data.converters import (
    obb_to_aabb,
    crop_dronevehicle_border,
    build_holdout_val_split,
)
from sfm_det.data.datasets import PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn

__all__ = [
    "PairedAerialTransform",
    "apply_sensor_perturbation",
    "PerturbationType",
    "obb_to_aabb",
    "crop_dronevehicle_border",
    "build_holdout_val_split",
    "PairedRGBIRDataset",
    "SyntheticRGBIRDataset",
    "paired_collate_fn",
]
