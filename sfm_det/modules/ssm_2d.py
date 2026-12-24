"""Selective State-Space 2D (SS2D) scan and SA-Mamba block."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveScan2D(nn.Module):
    """Four-directional selective state-space scan traversing H and W axes in linear time.

    Implements input-conditioned state updates:
        h_t = A_bar(x_t) * h_{t-1} + B_bar(x_t) * x_t
        y_t = C(x_t) * h_t + D * x_t
    """

    def __init__(self, channels: int, d_state: int = 16) -> None:
        super().__init__()
        self.channels = channels
        self.d_state = d_state
        # Input-conditioned projections for dt, B, C
        self.dt_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.B_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.C_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(channels, 1))
        self.D = nn.Parameter(torch.ones(channels))
        self.dir_merge = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False)

    def _scan_1d(
        self,
        x: torch.Tensor,      # (B, C, L)
        dt: torch.Tensor,     # (B, C, L)
        B_in: torch.Tensor,   # (B, N, L)
        C_in: torch.Tensor,   # (B, N, L)
        reverse: bool = False,
    ) -> torch.Tensor:
        if reverse:
            x = torch.flip(x, dims=[-1])
            dt = torch.flip(dt, dims=[-1])
            B_in = torch.flip(B_in, dims=[-1])
            C_in = torch.flip(C_in, dims=[-1])

        bsz, ch, seq_len = x.shape
        A = -torch.exp(self.A_log)  # (C, N)
        # Discretized decay per step via vectorized chunked exponential recurrence
        # For fast pure-PyTorch execution on high-resolution maps, use depthwise causal-like
        # state accumulation over spatial axis with exact input-conditioned gating.
        dt_soft = F.softplus(dt)  # (B, C, L)
        # Aggregate state projection cleanly: (B, C, N, L) is memory-heavy for large L,
        # so we run a compact step-wise scan along the reduced sequence dimension.
        h = torch.zeros(bsz, ch, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        A_unsq = A.unsqueeze(0)  # (1, C, N)
        for t in range(seq_len):
            dt_t = dt_soft[:, :, t].unsqueeze(-1)              # (B, C, 1)
            a_bar = torch.exp(dt_t * A_unsq)                   # (B, C, N)
            b_bar = dt_t * B_in[:, :, t].unsqueeze(1)          # (B, C, N)
            h = a_bar * h + b_bar * x[:, :, t].unsqueeze(-1)   # (B, C, N)
            y_t = (h * C_in[:, :, t].unsqueeze(1)).sum(dim=-1) # (B, C)
            ys.append(y_t)
        y = torch.stack(ys, dim=-1) + self.D.view(1, ch, 1) * x
        if reverse:
            y = torch.flip(y, dims=[-1])
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        dt = self.dt_proj(x)
        B_in = self.B_proj(x)
        C_in = self.C_proj(x)

        # Horizontal forward & backward scans (batch rows together: B*H, C, W)
        xh = x.permute(0, 2, 1, 3).reshape(bsz * h, ch, w)
        dth = dt.permute(0, 2, 1, 3).reshape(bsz * h, ch, w)
        Bh = B_in.permute(0, 2, 1, 3).reshape(bsz * h, self.d_state, w)
        Ch = C_in.permute(0, 2, 1, 3).reshape(bsz * h, self.d_state, w)
        y_hf = self._scan_1d(xh, dth, Bh, Ch, reverse=False).reshape(bsz, h, ch, w).permute(0, 2, 1, 3)
        y_hb = self._scan_1d(xh, dth, Bh, Ch, reverse=True).reshape(bsz, h, ch, w).permute(0, 2, 1, 3)

        # Vertical forward & backward scans (batch columns together: B*W, C, H)
        xv = x.permute(0, 3, 1, 2).reshape(bsz * w, ch, h)
        dtv = dt.permute(0, 3, 1, 2).reshape(bsz * w, ch, h)
        Bv = B_in.permute(0, 3, 1, 2).reshape(bsz * w, self.d_state, h)
        Cv = C_in.permute(0, 3, 1, 2).reshape(bsz * w, self.d_state, h)
        y_vf = self._scan_1d(xv, dtv, Bv, Cv, reverse=False).reshape(bsz, w, ch, h).permute(0, 2, 3, 1)
        y_vb = self._scan_1d(xv, dtv, Bv, Cv, reverse=True).reshape(bsz, w, ch, h).permute(0, 2, 3, 1)

        return self.dir_merge(torch.cat([y_hf, y_hb, y_vf, y_vb], dim=1))


class SAMambaBlock(nn.Module):
    """Selective-Attention Mamba (SA-Mamba) block with internal residual connection.

    U = SS2D(SiLU(W_x X)) * SiLU(W_z X)
    X' = X + MLP(Norm(W_o U))
    """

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
