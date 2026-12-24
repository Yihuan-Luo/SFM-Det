"""Dual MobileMamba-style backbone streams producing P3-P5 feature pyramids."""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class DWInvertedResidual(nn.Module):
    """Lightweight depthwise-separable block with local receptive field mixing."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 3) -> None:
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class MobileMambaStage(nn.Module):
    """MobileMamba-style stage combining local depthwise filtering and global context gating."""

    def __init__(self, in_ch: int, out_ch: int, depth: int = 2, stride: int = 2) -> None:
        super().__init__()
        layers: List[nn.Module] = [DWInvertedResidual(in_ch, out_ch, stride=stride)]
        for _ in range(depth - 1):
            layers.append(DWInvertedResidual(out_ch, out_ch, stride=1))
        self.blocks = nn.Sequential(*layers)
        self.context_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(out_ch // 4, 16), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(out_ch // 4, 16), out_ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(x)
        return h * self.context_gate(h) + h


class MobileMambaStream(nn.Module):
    """Single-modality MobileMamba-style backbone outputting strides {8, 16, 32} (P3-P5)."""

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Tuple[int, int, int] = (128, 256, 512),
        proj_dim: int = 256,
    ) -> None:
        super().__init__()
        c3, c4, c5 = stage_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage3 = MobileMambaStage(64, c3, depth=2, stride=2)   # stride 8
        self.stage4 = MobileMambaStage(c3, c4, depth=3, stride=2)   # stride 16
        self.stage5 = MobileMambaStage(c4, c5, depth=2, stride=2)   # stride 32

        self.proj3 = nn.Sequential(nn.Conv2d(c3, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj4 = nn.Sequential(nn.Conv2d(c4, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj5 = nn.Sequential(nn.Conv2d(c5, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))

    def forward(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        s = self.stem(x)
        b3 = self.stage3(s)
        b4 = self.stage4(b3)
        b5 = self.stage5(b4)
        return {3: self.proj3(b3), 4: self.proj4(b4), 5: self.proj5(b5)}


class DualMobileMambaBackbone(nn.Module):
    """Modality-specific RGB (3-ch) and infrared (1-ch) MobileMamba streams with shared topology."""

    def __init__(
        self,
        stage_channels: Tuple[int, int, int] = (128, 256, 512),
        proj_dim: int = 256,
        ir_init_from_rgb_mean: bool = True,
    ) -> None:
        super().__init__()
        self.rgb_stream = MobileMambaStream(3, stage_channels=stage_channels, proj_dim=proj_dim)
        self.ir_stream = MobileMambaStream(1, stage_channels=stage_channels, proj_dim=proj_dim)
        if ir_init_from_rgb_mean:
            self.init_ir_stem_from_rgb()

    @torch.no_grad()
    def init_ir_stem_from_rgb(self) -> None:
        """Initialize the 1-channel infrared stem conv by averaging RGB first-layer weights."""
        rgb_conv = self.rgb_stream.stem[0]
        ir_conv = self.ir_stream.stem[0]
        if isinstance(rgb_conv, nn.Conv2d) and isinstance(ir_conv, nn.Conv2d):
            ir_conv.weight.copy_(rgb_conv.weight.mean(dim=1, keepdim=True))

    def forward(
        self, img_rgb: torch.Tensor, img_ir: torch.Tensor
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if img_ir.shape[1] == 3:
            img_ir = img_ir.mean(dim=1, keepdim=True)
        return self.rgb_stream(img_rgb), self.ir_stream(img_ir)
