"""Dual MobileMamba-style backbone streams producing P3-P5 feature pyramids.

Each stream combines depthwise-separable local mixing with SA-Mamba blocks
(selective state-space scans) in the two low-resolution stages, following the
local/global split of MobileMamba. The visible and infrared streams share the
block topology but have separate weights, normalization, and projections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from sfm_det.modules.ssm_2d import SAMambaBlock


class DWInvertedResidual(nn.Module):
    """Depthwise-separable block with a residual when shapes allow."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 3) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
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
    """Local depthwise blocks, optionally followed by global SA-Mamba blocks."""

    def __init__(self, in_ch: int, out_ch: int, depth: int = 2, stride: int = 2,
                 num_mamba: int = 0, d_state: int = 16) -> None:
        super().__init__()
        layers: List[nn.Module] = [DWInvertedResidual(in_ch, out_ch, stride=stride)]
        for _ in range(depth - 1):
            layers.append(DWInvertedResidual(out_ch, out_ch, stride=1))
        for _ in range(num_mamba):
            layers.append(SAMambaBlock(out_ch, d_state=d_state))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class MobileMambaStream(nn.Module):
    """Single-modality stream with outputs at strides 8, 16, and 32 (P3-P5)."""

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Tuple[int, int, int] = (128, 256, 512),
        proj_dim: int = 256,
        d_state: int = 16,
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
        self.stage3 = MobileMambaStage(64, c3, depth=2, stride=2, num_mamba=0)
        self.stage4 = MobileMambaStage(c3, c4, depth=2, stride=2, num_mamba=1, d_state=d_state)
        self.stage5 = MobileMambaStage(c4, c5, depth=1, stride=2, num_mamba=1, d_state=d_state)

        # Modality-specific channel projections P_l^m = PW_l^m(B_l^m)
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
    """Visible (3-channel) and infrared (1-channel) streams with shared topology."""

    def __init__(
        self,
        stage_channels: Tuple[int, int, int] = (128, 256, 512),
        proj_dim: int = 256,
        ir_init_from_rgb_mean: bool = True,
        pretrained_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.rgb_stream = MobileMambaStream(3, stage_channels=stage_channels, proj_dim=proj_dim)
        self.ir_stream = MobileMambaStream(1, stage_channels=stage_channels, proj_dim=proj_dim)
        if pretrained_path:
            self.load_pretrained(pretrained_path)
        if ir_init_from_rgb_mean:
            self.init_ir_from_rgb()

    @torch.no_grad()
    def load_pretrained(self, path: str) -> None:
        """Load a single-stream checkpoint into the visible stream and copy it to the infrared stream."""
        state = torch.load(Path(path), map_location="cpu")
        state = state.get("model", state.get("state_dict", state))
        missing, unexpected = self.rgb_stream.load_state_dict(state, strict=False)
        ir_state = {k: v for k, v in self.rgb_stream.state_dict().items() if not k.startswith("stem.0.")}
        self.ir_stream.load_state_dict(ir_state, strict=False)
        print(f"[backbone] loaded {path}: {len(missing)} missing, {len(unexpected)} unexpected keys")

    @torch.no_grad()
    def init_ir_from_rgb(self) -> None:
        """Initialize the 1-channel infrared stem by averaging the RGB stem weights over channels."""
        rgb_conv, ir_conv = self.rgb_stream.stem[0], self.ir_stream.stem[0]
        ir_conv.weight.copy_(rgb_conv.weight.mean(dim=1, keepdim=True))

    def forward(self, img_rgb: torch.Tensor, img_ir: torch.Tensor
                ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if img_ir.shape[1] == 3:
            img_ir = img_ir.mean(dim=1, keepdim=True)
        return self.rgb_stream(img_rgb), self.ir_stream(img_ir)
