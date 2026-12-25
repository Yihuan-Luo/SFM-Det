"""Dual MobileMamba-style backbone streams with genuine selective state-space blocks and ImageNet weight loading."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from sfm_det.modules.ssm_2d import SAMambaBlock


class DWInvertedResidual(nn.Module):
    """Lightweight depthwise-separable local receptive field block."""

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
    """MobileMamba stage combining local depthwise filtering with selective state-space (SA-Mamba) scanning."""

    def __init__(self, in_ch: int, out_ch: int, depth: int = 2, stride: int = 2, d_state: int = 16) -> None:
        super().__init__()
        layers: List[nn.Module] = [DWInvertedResidual(in_ch, out_ch, stride=stride)]
        for _ in range(depth - 1):
            layers.append(DWInvertedResidual(out_ch, out_ch, stride=1))
        self.local_blocks = nn.Sequential(*layers)
        # Partition half the channels for selective state-space scanning (MobileMamba hybrid design)
        self.ssm_ch = out_ch // 2
        self.ssm_block = SAMambaBlock(self.ssm_ch, d_state=d_state, mlp_ratio=1.5)
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.local_blocks(x)
        h_ssm, h_loc = torch.split(h, [self.ssm_ch, h.shape[1] - self.ssm_ch], dim=1)
        h_ssm = self.ssm_block(h_ssm)
        return h + self.fuse(torch.cat([h_ssm, h_loc], dim=1))


class MobileMambaStream(nn.Module):
    """Single-modality MobileMamba backbone outputting strides {8, 16, 32} (P3-P5)."""

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Tuple[int, int, int] = (256, 512, 1024),
        stage_depths: Tuple[int, int, int] = (2, 4, 3),
        proj_dim: int = 256,
        d_state: int = 16,
    ) -> None:
        super().__init__()
        c3, c4, c5 = stage_channels
        d3, d4, d5 = stage_depths
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage3 = MobileMambaStage(64, c3, depth=d3, stride=2, d_state=d_state)   # stride 8
        self.stage4 = MobileMambaStage(c3, c4, depth=d4, stride=2, d_state=d_state)   # stride 16
        self.stage5 = MobileMambaStage(c4, c5, depth=d5, stride=2, d_state=d_state)   # stride 32

        self.proj3 = nn.Sequential(nn.Conv2d(c3, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj4 = nn.Sequential(nn.Conv2d(c4, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))
        self.proj5 = nn.Sequential(nn.Conv2d(c5, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim))

    def load_imagenet_weights(self, checkpoint_path: Optional[str | Path] = None) -> bool:
        """Load ImageNet-1K pretrained weights from a local checkpoint if provided."""
        if checkpoint_path is None:
            return False
        ckpt_p = Path(checkpoint_path)
        if not ckpt_p.exists():
            warnings.warn(f"Pretrained backbone checkpoint not found at {ckpt_p}; using random initialization.")
            return False
        state = torch.load(ckpt_p, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.load_state_dict(state, strict=False)
        return True

    def forward(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        s = self.stem(x)
        b3 = self.stage3(s)
        b4 = self.stage4(b3)
        b5 = self.stage5(b4)
        return {3: self.proj3(b3), 4: self.proj4(b4), 5: self.proj5(b5)}


class DualMobileMambaBackbone(nn.Module):
    """Modality-specific RGB (3-ch) and infrared (1-ch) MobileMamba streams."""

    def __init__(
        self,
        stage_channels: Tuple[int, int, int] = (256, 512, 1024),
        proj_dim: int = 256,
        ir_init_from_rgb_mean: bool = True,
        pretrained_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.rgb_stream = MobileMambaStream(3, stage_channels=stage_channels, proj_dim=proj_dim)
        self.ir_stream = MobileMambaStream(1, stage_channels=stage_channels, proj_dim=proj_dim)
        if pretrained_path is not None:
            self.rgb_stream.load_imagenet_weights(pretrained_path)
            self.ir_stream.load_imagenet_weights(pretrained_path)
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
