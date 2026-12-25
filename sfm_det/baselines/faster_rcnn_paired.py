"""Paired RGB-Infrared Faster R-CNN (ResNet-50 FPN) with level-wise concatenation fusion."""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class PairedFasterRCNN(nn.Module):
    """4-channel paired RGB+IR Faster R-CNN (ResNet-50 FPN) baseline."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        try:
            model = fasterrcnn_resnet50_fpn(weights=weights)
        except Exception as exc:
            warnings.warn(f"Could not load pretrained Faster R-CNN weights ({exc}); using random init.")
            model = fasterrcnn_resnet50_fpn(weights=None)

        # Expand ResNet-50 conv1 from 3 channels to 4 channels (RGB + IR), initializing IR channel with RGB mean
        old_conv = model.backbone.body.conv1
        new_conv = nn.Conv2d(
            4, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            new_conv.weight[:, 3:4].copy_(old_conv.weight.mean(dim=1, keepdim=True))
        model.backbone.body.conv1 = new_conv

        # Update normalization stats for 4 channels
        model.transform.image_mean = [0.485, 0.456, 0.406, 0.5]
        model.transform.image_std = [0.229, 0.224, 0.225, 0.5]

        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
        self.detector = model

    def forward(
        self,
        img_rgb: torch.Tensor,
        img_ir: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        if img_ir.shape[1] == 3:
            img_ir = img_ir.mean(dim=1, keepdim=True)
        paired = torch.cat([img_rgb, img_ir], dim=1)  # (B, 4, H, W)
        imgs = [paired[i] for i in range(paired.shape[0])]
        if targets is not None:
            return self.detector(imgs, targets)
        return self.detector(imgs)
