"""ResNet-18 RGB-only backbone stream producing P3-P5 projected feature maps."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet18RGBBackbone(nn.Module):
    """Lightweight ResNet-18 stream for the RGB-only RT-DETR-R18 baseline."""

    def __init__(self, proj_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))

        self.proj3 = nn.Sequential(nn.Conv2d(128, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj4 = nn.Sequential(nn.Conv2d(256, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj5 = nn.Sequential(nn.Conv2d(512, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))

    def forward(self, img_rgb: torch.Tensor) -> Dict[int, torch.Tensor]:
        x = self.layer1(self.stem(img_rgb))
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {3: self.proj3(c3), 4: self.proj4(c4), 5: self.proj5(c5)}
