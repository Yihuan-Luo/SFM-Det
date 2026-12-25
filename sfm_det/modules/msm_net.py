"""Multi-Scale Mamba Network (MSM-Net) and width-matched context controls."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfm_det.modules.ssm_2d import SAMambaBlock


class MSMNet(nn.Module):
    """Scale-partitioned selective state-space context block with outer residual.

    Supports three width-matched variants:
      - "multi_scale": K=4 channel partitions processed at scales {1, 1/2, 1/4, 1/8}.
      - "single_scale": Single-scale selective scan at full resolution (scale=1).
      - "dwconv": Width-matched local depthwise convolution control.
    """

    def __init__(
        self,
        channels: int = 256,
        num_branches: int = 4,
        scale_factors: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
        d_state: int = 16,
        variant: str = "multi_scale",
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_branches = num_branches
        self.scale_factors = scale_factors[:num_branches]
        self.variant = variant

        self.in_proj = nn.Conv2d(channels, channels, 1, bias=False)

        if variant == "multi_scale":
            assert channels % num_branches == 0, "channels must be divisible by num_branches"
            branch_ch = channels // num_branches
            self.branch_dw = nn.ModuleList(
                [nn.Conv2d(branch_ch, branch_ch, 3, padding=1, groups=branch_ch, bias=False) for _ in range(num_branches)]
            )
            self.branch_ssm = nn.ModuleList(
                [SAMambaBlock(branch_ch, d_state=d_state) for _ in range(num_branches)]
            )
        elif variant == "single_scale":
            mid_ch = max(channels // 4, 64)
            self.single_reduce = nn.Conv2d(channels, mid_ch, 1, bias=False)
            self.single_dw = nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False)
            self.single_ssm = SAMambaBlock(mid_ch, d_state=d_state, mlp_ratio=1.0)
            self.single_expand = nn.Conv2d(mid_ch, channels, 1, bias=False)
        elif variant == "dwconv":
            self.local_block = nn.Sequential(
                nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            )
        else:
            raise ValueError(f"Unsupported MSMNet variant: {variant}")

        self.reassemble = nn.Conv2d(channels, channels, 1, bias=False)

        # Channel-spatial attention (a_c (x) a_s)
        self.ch_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 4, 16), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(channels // 4, 16), channels, 1),
            nn.Sigmoid(),
        )
        self.sp_attn = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        proj = self.in_proj(x)

        if self.variant == "multi_scale":
            chunks = torch.chunk(proj, self.num_branches, dim=1)
            branch_outs = []
            for k, (xk, scale) in enumerate(zip(chunks, self.scale_factors)):
                if scale < 1.0:
                    th = max(1, int(h * scale))
                    tw = max(1, int(w * scale))
                    sk = F.adaptive_avg_pool2d(xk, (th, tw))
                else:
                    sk = xk
                vk = F.silu(self.branch_dw[k](sk))
                zk = self.branch_ssm[k](vk)
                if zk.shape[-2:] != (h, w):
                    zk = F.interpolate(zk, size=(h, w), mode="bilinear", align_corners=False)
                branch_outs.append(zk)
            u = self.reassemble(torch.cat(branch_outs, dim=1))
        elif self.variant == "single_scale":
            v = F.silu(self.single_dw(self.single_reduce(proj)))
            u = self.reassemble(self.single_expand(self.single_ssm(v)))
        else:
            u = self.reassemble(self.local_block(proj))

        a_c = self.ch_attn(u)
        a_s = self.sp_attn(u)
        return self.out_proj(x + (a_c * a_s) * u)
