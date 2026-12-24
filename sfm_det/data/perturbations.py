"""Sensor perturbation operators for robustness and correspondence diagnostics."""

from __future__ import annotations

from enum import Enum
from typing import Tuple
import torch


class PerturbationType(str, Enum):
    CLEAN = "clean"
    RGB_DIMMING = "rgb_dimming"
    IR_NOISE = "ir_noise"
    IR_SHIFT_2 = "ir_shift_2"       # 2 P3 feature cells = 16 input pixels
    IR_SHIFT_4 = "ir_shift_4"       # 4 P3 feature cells = 32 input pixels
    SHUFFLED_IR = "shuffled_ir"     # Cross-scene infrared mismatch
    IR_ABSENT_ZERO = "ir_absent_zero"  # All-zero IR tensor, v_ir = 1 (like-for-like)
    IR_ABSENT_FLAG = "ir_absent_flag"  # All-zero IR tensor, v_ir = 0 (flag-aware fallback)


def apply_sensor_perturbation(
    img_rgb: torch.Tensor,
    img_ir: torch.Tensor,
    perturbation: PerturbationType | str,
    dim_factor: float = 0.25,
    noise_std: float = 0.15,
    p3_stride: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Apply a controlled sensor perturbation and return (rgb_out, ir_out, v_ir)."""
    p = PerturbationType(perturbation) if isinstance(perturbation, str) else perturbation
    rgb = img_rgb.clone()
    ir = img_ir.clone()
    v_ir = 1

    if p == PerturbationType.CLEAN:
        return rgb, ir, v_ir

    if p == PerturbationType.RGB_DIMMING:
        rgb = (rgb * dim_factor).clamp(0.0, 1.0)
    elif p == PerturbationType.IR_NOISE:
        ir = (ir + torch.randn_like(ir) * noise_std).clamp(0.0, 1.0)
    elif p == PerturbationType.IR_SHIFT_2:
        shift_px = 2 * p3_stride  # 16 pixels
        ir = torch.roll(ir, shifts=(shift_px, shift_px), dims=(-2, -1))
    elif p == PerturbationType.IR_SHIFT_4:
        shift_px = 4 * p3_stride  # 32 pixels (matches 4-cell offset cap at P3)
        ir = torch.roll(ir, shifts=(shift_px, shift_px), dims=(-2, -1))
    elif p == PerturbationType.SHUFFLED_IR:
        if ir.shape[0] > 1:
            ir = torch.roll(ir, shifts=1, dims=0)
        else:
            # Single-image fallback: flip both axes to break spatial correspondence
            ir = torch.flip(ir, dims=(-2, -1))
    elif p == PerturbationType.IR_ABSENT_ZERO:
        ir = torch.zeros_like(ir)
        v_ir = 1
    elif p == PerturbationType.IR_ABSENT_FLAG:
        ir = torch.zeros_like(ir)
        v_ir = 0

    return rgb, ir, v_ir
