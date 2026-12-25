"""ResNet-18 RGB-only backbone stream with torchvision ImageNet-1K weight loading."""

from __future__ import annotations

import warnings
from typing import Dict
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18RGBBackbone(nn.Module):
    """ResNet-18 stream for the RGB-only RT-DETR-R18 baseline, supporting ImageNet-1K weights."""

    def __init__(self, proj_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            net = resnet18(weights=weights)
        except Exception as exc:
            warnings.warn(f"Could not load torchvision ImageNet-1K ResNet-18 weights ({exc}); falling back to random init.")
            net = resnet18(weights=None)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2  # stride 8, 128 ch
        self.layer3 = net.layer3  # stride 16, 256 ch
        self.layer4 = net.layer4  # stride 32, 512 ch

        self.proj3 = nn.Sequential(nn.Conv2d(128, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj4 = nn.Sequential(nn.Conv2d(256, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj5 = nn.Sequential(nn.Conv2d(512, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))

    def forward(self, img_rgb: torch.Tensor) -> Dict[int, torch.Tensor]:
        x = self.layer1(self.stem(img_rgb))
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {3: self.proj3(c3), 4: self.proj4(c4), 5: self.proj5(c5)}
