"""Dataset conversion utilities: DroneVehicle 100-px border crop, OBB->AABB, and 10% holdout splits."""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple
import numpy as np


def obb_to_aabb(poly_xy: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert an 8-value oriented polygon [x1,y1,x2,y2,x3,y3,x4,y4] to enclosing AABB (x1,y1,x2,y2)."""
    xs = poly_xy[0::2]
    ys = poly_xy[1::2]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def crop_dronevehicle_border(
    img_rgb: np.ndarray,
    img_ir: np.ndarray,
    boxes_xyxy: np.ndarray,
    border_px: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove the paired 100-px white border from DroneVehicle images and shift coordinates identically."""
    h, w = img_rgb.shape[:2]
    rgb_crop = img_rgb[border_px : h - border_px, border_px : w - border_px]
    ir_crop = img_ir[border_px : h - border_px, border_px : w - border_px]
    new_h, new_w = rgb_crop.shape[:2]

    if boxes_xyxy.size == 0:
        return rgb_crop, ir_crop, boxes_xyxy

    shifted = boxes_xyxy.copy().astype(np.float32)
    shifted[:, [0, 2]] = np.clip(shifted[:, [0, 2]] - border_px, 0, new_w)
    shifted[:, [1, 3]] = np.clip(shifted[:, [1, 3]] - border_px, 0, new_h)
    valid = (shifted[:, 2] - shifted[:, 0] > 1.0) & (shifted[:, 3] - shifted[:, 1] > 1.0)
    return rgb_crop, ir_crop, shifted[valid]


def build_holdout_val_split(
    sample_ids: Sequence[str],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Deterministically carve a held-out validation subset from a training partition."""
    items = list(sample_ids)
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * val_ratio)))
    return items[n_val:], items[:n_val]
