"""Cross-Scale Complementary Feature Fusion (CCFF) pyramid."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class FSCFMerge(nn.Module):
    """Frequency-Spatial Complementary Fusion merge unit with explicit primary residual.

    Applies a depthwise 3x3 local filter, pointwise projection, and learned source gate.
    """

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.dw_conv = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2, bias=False)
        self.pw_proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
        if secondary.shape[-2:] != primary.shape[-2:]:
            secondary = F.interpolate(secondary, size=primary.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([primary, secondary], dim=1)
        merged = self.pw_proj(self.dw_conv(cat))
        g = self.gate(cat)
        return primary + g * merged


class CCFF(nn.Module):
    """Top-down and bottom-up Cross-Scale Complementary Feature Fusion over {P3, P4, P5}."""

    def __init__(self, channels: int = 256, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.td_4 = FSCFMerge(channels)
            self.td_3 = FSCFMerge(channels)
            self.down_34 = nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False)
            self.down_45 = nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False)
            self.bu_4 = FSCFMerge(channels)
            self.bu_5 = FSCFMerge(channels)

    def forward(self, pyramid: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        if not self.enabled:
            return {3: pyramid[3], 4: pyramid[4], 5: pyramid[5]}

        # Top-down pass
        u5 = pyramid[5]
        u4 = self.td_4(pyramid[4], u5)
        u3 = self.td_3(pyramid[3], u4)

        # Bottom-up pass
        g3 = u3
        g4 = self.bu_4(u4, self.down_34(g3))
        g5 = self.bu_5(u5, self.down_45(g4))
        return {3: g3, 4: g4, 5: g5}
