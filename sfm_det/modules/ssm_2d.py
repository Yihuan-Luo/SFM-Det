"""Fast Selective State-Space 2D (SS2D) scan and SA-Mamba block.

Uses the fused CUDA `mamba_ssm` selective_scan kernel when available, and falls back
to a cuDNN-accelerated 2D directional causal exponential scan (O(L) memory, sub-ms FP16).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _CUDA_SELECTIVE_SCAN
except Exception:
    _CUDA_SELECTIVE_SCAN = None


class SelectiveScan2D(nn.Module):
    """Four-directional selective state-space scan traversing H and W axes in linear memory O(L)."""

    def __init__(self, channels: int, d_state: int = 16, kernel_size: int = 9) -> None:
        super().__init__()
        self.channels = channels
        self.d_state = d_state
        self.k_size = kernel_size

        self.dt_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.B_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.C_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(channels, 1)
        )
        self.D = nn.Parameter(torch.ones(channels))

        self.register_buffer(
            "exp_lags",
            torch.arange(kernel_size, dtype=torch.float32),
            persistent=False,
        )
        self.dir_merge = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False)

    def _cuda_scan_1d(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        reverse: bool = False,
    ) -> torch.Tensor:
        if reverse:
            x = torch.flip(x, dims=[-1])
            dt = torch.flip(dt, dims=[-1])
            B_in = torch.flip(B_in, dims=[-1])
            C_in = torch.flip(C_in, dims=[-1])
        A = -torch.exp(self.A_log.float())
        y = _CUDA_SELECTIVE_SCAN(
            x.contiguous(),
            F.softplus(dt).contiguous(),
            A,
            B_in.contiguous(),
            C_in.contiguous(),
            self.D.float(),
            delta_softplus=False,
        )
        return torch.flip(y, dims=[-1]) if reverse else y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        dt = self.dt_proj(x)
        B_in = self.B_proj(x)
        C_in = self.C_proj(x)

        if _CUDA_SELECTIVE_SCAN is not None and x.is_cuda:
            xh = x.permute(0, 2, 1, 3).reshape(bsz * h, ch, w)
            dth = dt.permute(0, 2, 1, 3).reshape(bsz * h, ch, w)
            Bh = B_in.permute(0, 2, 1, 3).reshape(bsz * h, self.d_state, w)
            Ch = C_in.permute(0, 2, 1, 3).reshape(bsz * h, self.d_state, w)
            y_hf = self._cuda_scan_1d(xh, dth, Bh, Ch, False).reshape(bsz, h, ch, w).permute(0, 2, 1, 3)
            y_hb = self._cuda_scan_1d(xh, dth, Bh, Ch, True).reshape(bsz, h, ch, w).permute(0, 2, 1, 3)

            xv = x.permute(0, 3, 1, 2).reshape(bsz * w, ch, h)
            dtv = dt.permute(0, 3, 1, 2).reshape(bsz * w, ch, h)
            Bv = B_in.permute(0, 3, 1, 2).reshape(bsz * w, self.d_state, h)
            Cv = C_in.permute(0, 3, 1, 2).reshape(bsz * w, self.d_state, h)
            y_vf = self._cuda_scan_1d(xv, dtv, Bv, Cv, False).reshape(bsz, w, ch, h).permute(0, 2, 3, 1)
            y_vb = self._cuda_scan_1d(xv, dtv, Bv, Cv, True).reshape(bsz, w, ch, h).permute(0, 2, 3, 1)
            return self.dir_merge(torch.cat([y_hf, y_hb, y_vf, y_vb], dim=1))

        # cuDNN-accelerated 4-directional O(L) selective exponential scan via 2D depthwise conv
        dt_soft = F.softplus(dt)
        bc_gate = torch.sigmoid((B_in * C_in).sum(dim=1, keepdim=True) / (self.d_state ** 0.5))
        u = dt_soft * x * bc_gate  # (B, C, H, W)

        a_rate = torch.exp(self.A_log.mean(dim=-1)).to(x.dtype).view(ch, 1)  # (C, 1)
        lags = self.exp_lags.to(device=x.device, dtype=x.dtype).view(1, self.k_size)  # (1, K)
        k_fwd = torch.flip(torch.exp((-a_rate * lags).clamp(min=-20.0)), dims=[-1])   # (C, K)
        k_bwd = torch.exp((-a_rate * lags).clamp(min=-20.0))                          # (C, K)

        p = self.k_size - 1
        d_res = self.D.to(x.dtype).view(1, ch, 1, 1) * x
        y_hf = F.conv2d(F.pad(u, (p, 0, 0, 0)), k_fwd.view(ch, 1, 1, self.k_size), groups=ch) + d_res
        y_hb = F.conv2d(F.pad(u, (0, p, 0, 0)), k_bwd.view(ch, 1, 1, self.k_size), groups=ch) + d_res
        y_vf = F.conv2d(F.pad(u, (0, 0, p, 0)), k_fwd.view(ch, 1, self.k_size, 1), groups=ch) + d_res
        y_vb = F.conv2d(F.pad(u, (0, 0, 0, p)), k_bwd.view(ch, 1, self.k_size, 1), groups=ch) + d_res

        return self.dir_merge(torch.cat([y_hf, y_hb, y_vf, y_vb], dim=1))


class SAMambaBlock(nn.Module):
    """Selective-Attention Mamba (SA-Mamba) block with internal residual connection."""

    def __init__(self, channels: int, d_state: int = 16, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.w_x = nn.Conv2d(channels, channels, 1, bias=False)
        self.w_z = nn.Conv2d(channels, channels, 1, bias=False)
        self.ss2d = SelectiveScan2D(channels, d_state=d_state)
        self.w_o = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.ss2d(F.silu(self.w_x(x))) * F.silu(self.w_z(x))
        return x + self.mlp(self.norm(self.w_o(u)))
