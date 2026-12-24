"""Joint paired geometric augmentations and RGB-only photometric jitter."""

from __future__ import annotations

import random
from typing import Dict, Tuple
import torch
import torch.nn.functional as F


class PairedAerialTransform:
    """Applies identical geometric transforms to (RGB, IR, boxes) and mild photometric jitter to RGB only."""

    def __init__(
        self,
        width: int = 640,
        height: int = 512,
        hflip_prob: float = 0.5,
        scale_jitter: Tuple[float, float] = (0.8, 1.2),
        rgb_photometric_jitter: bool = True,
        is_train: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.hflip_prob = hflip_prob
        self.scale_jitter = scale_jitter
        self.rgb_photometric_jitter = rgb_photometric_jitter
        self.is_train = is_train

    def __call__(
        self,
        img_rgb: torch.Tensor,  # (3, H, W) in [0, 1]
        img_ir: torch.Tensor,   # (1, H, W) in [0, 1]
        target: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        boxes = target["boxes"].clone()  # normalized cxcywh in [0, 1]
        labels = target["labels"].clone()

        # Resize to target (height, width)
        if img_rgb.shape[-2:] != (self.height, self.width):
            img_rgb = F.interpolate(img_rgb.unsqueeze(0), size=(self.height, self.width), mode="bilinear", align_corners=False).squeeze(0)
            img_ir = F.interpolate(img_ir.unsqueeze(0), size=(self.height, self.width), mode="bilinear", align_corners=False).squeeze(0)

        if self.is_train:
            # Paired horizontal flip (p = 0.5)
            if random.random() < self.hflip_prob:
                img_rgb = torch.flip(img_rgb, dims=[-1])
                img_ir = torch.flip(img_ir, dims=[-1])
                if boxes.numel() > 0:
                    boxes[:, 0] = 1.0 - boxes[:, 0]

            # Paired scale jitter (0.8 - 1.2x) with center crop/pad back to (H, W)
            s_min, s_max = self.scale_jitter
            scale = random.uniform(s_min, s_max)
            if abs(scale - 1.0) > 1e-3:
                nh = max(32, int(round(self.height * scale)))
                nw = max(32, int(round(self.width * scale)))
                rgb_s = F.interpolate(img_rgb.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
                ir_s = F.interpolate(img_ir.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)

                canvas_rgb = torch.zeros_like(img_rgb)
                canvas_ir = torch.zeros_like(img_ir)
                copy_h = min(nh, self.height)
                copy_w = min(nw, self.width)
                src_y = (nh - copy_h) // 2
                src_x = (nw - copy_w) // 2
                dst_y = (self.height - copy_h) // 2
                dst_x = (self.width - copy_w) // 2
                canvas_rgb[:, dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = rgb_s[:, src_y : src_y + copy_h, src_x : src_x + copy_w]
                canvas_ir[:, dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = ir_s[:, src_y : src_y + copy_h, src_x : src_x + copy_w]
                img_rgb, img_ir = canvas_rgb, canvas_ir

                if boxes.numel() > 0:
                    boxes[:, 0] = (boxes[:, 0] - 0.5) * scale + 0.5
                    boxes[:, 1] = (boxes[:, 1] - 0.5) * scale + 0.5
                    boxes[:, 2] = boxes[:, 2] * scale
                    boxes[:, 3] = boxes[:, 3] * scale
                    keep = (boxes[:, 0] > 0.0) & (boxes[:, 0] < 1.0) & (boxes[:, 1] > 0.0) & (boxes[:, 1] < 1.0)
                    boxes = boxes[keep].clamp(0.0, 1.0)
                    labels = labels[keep]

            # Mild RGB-only photometric jitter
            if self.rgb_photometric_jitter:
                gain = random.uniform(0.85, 1.15)
                bias = random.uniform(-0.05, 0.05)
                img_rgb = (img_rgb * gain + bias).clamp(0.0, 1.0)

        out_target = dict(target)
        out_target["boxes"] = boxes
        out_target["labels"] = labels
        return img_rgb, img_ir, out_target
