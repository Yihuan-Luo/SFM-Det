"""Selective state-space 2D scan (SS2D) and the SA-Mamba block.

The scan implements the input-conditioned recurrence

    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
    y_t = C_t^T h_t + D * x_t

along four directions (left-to-right, right-to-left, top-to-bottom,
bottom-to-top). The recurrence is evaluated in parallel over the sequence
with a log-space cumulative sum, so its cost grows linearly with sequence
length and it needs no Python loop over positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-12

try:  # Optional fused CUDA kernel from the official Mamba package
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _mamba_scan_fn
except Exception:  # pragma: no cover - depends on the environment
    _mamba_scan_fn = None


def has_fused_scan() -> bool:
    return _mamba_scan_fn is not None


def selective_scan(
    x: torch.Tensor,   # (Bt, C, L)
    dt: torch.Tensor,  # (Bt, C, L), already positive
    B: torch.Tensor,   # (Bt, N, L)
    C: torch.Tensor,   # (Bt, N, L)
    A: torch.Tensor,   # (C, N), negative
    D: torch.Tensor,   # (C,)
) -> torch.Tensor:
    """Parallel selective scan. Returns y of shape (Bt, C, L)."""
    if _mamba_scan_fn is not None and x.is_cuda:
        return _mamba_scan_fn(x.contiguous(), dt.contiguous(), A.float().contiguous(),
                              B.contiguous(), C.contiguous(), D.float()).to(x.dtype)
    in_dtype = x.dtype
    x, dt, B, C = x.float(), dt.float(), B.float(), C.float()
    A, D = A.float(), D.float()

    # Cumulative log-decay: la_t = sum_{k<=t} dt_k * A  (non-increasing, <= 0)
    log_decay = dt.unsqueeze(2) * A[None, :, :, None]           # (Bt, C, N, L)
    la = torch.cumsum(log_decay, dim=-1)
    # Input term u_k = dt_k * B_k * x_k
    u = dt.unsqueeze(2) * B.unsqueeze(1) * x.unsqueeze(2)       # (Bt, C, N, L)

    # h_t = sum_{k<=t} exp(la_t - la_k) u_k, split into positive and negative
    # parts so that every exponent stays <= 0. The same eps is added to both
    # parts and cancels in the difference.
    pos = torch.log(u.clamp(min=0.0) + _EPS) - la
    neg = torch.log((-u).clamp(min=0.0) + _EPS) - la
    h = torch.exp(la + torch.logcumsumexp(pos, dim=-1)) - torch.exp(la + torch.logcumsumexp(neg, dim=-1))

    y = (h * C.unsqueeze(1)).sum(dim=2) + D.view(1, -1, 1) * x
    return y.to(in_dtype)


def selective_scan_reference(x, dt, B, C, A, D) -> torch.Tensor:
    """Sequential reference implementation (used only in tests)."""
    bt, ch, length = x.shape
    h = torch.zeros(bt, ch, A.shape[1], dtype=torch.float64, device=x.device)
    ys = []
    for t in range(length):
        a = torch.exp(dt[:, :, t, None].double() * A[None].double())
        h = a * h + dt[:, :, t, None].double() * B[:, None, :, t].double() * x[:, :, t, None].double()
        ys.append((h * C[:, None, :, t].double()).sum(-1))
    return (torch.stack(ys, -1) + D.view(1, -1, 1).double() * x.double()).to(x.dtype)


class SelectiveScan2D(nn.Module):
    """Four-directional selective scan over a 2D feature map."""

    def __init__(self, channels: int, d_state: int = 16) -> None:
        super().__init__()
        self.channels = channels
        self.d_state = d_state
        self.dt_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.B_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.C_proj = nn.Conv2d(channels, d_state, kernel_size=1, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(channels, 1))
        self.D = nn.Parameter(torch.ones(channels))
        self.dir_merge = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False)
        nn.init.constant_(self.dt_proj.bias, -2.0)  # small initial step size

    def _scan_both_ways(self, x, dt, B, C) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward and reverse scans along the last axis."""
        A = -torch.exp(self.A_log)
        fwd = selective_scan(x, dt, B, C, A, self.D)
        flip = [torch.flip(t, dims=[-1]) for t in (x, dt, B, C)]
        bwd = torch.flip(selective_scan(*flip, A, self.D), dims=[-1])
        return fwd, bwd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        dt = F.softplus(self.dt_proj(x))
        B_in = self.B_proj(x)
        C_in = self.C_proj(x)

        def rows(t):  # (B, c, H, W) -> (B*H, c, W)
            return t.permute(0, 2, 1, 3).reshape(bsz * h, t.shape[1], w)

        def cols(t):  # (B, c, H, W) -> (B*W, c, H)
            return t.permute(0, 3, 1, 2).reshape(bsz * w, t.shape[1], h)

        xr, dtr, Br, Cr = rows(x), rows(dt), rows(B_in), rows(C_in)
        xc, dtc, Bc, Cc = cols(x), cols(dt), cols(B_in), cols(C_in)

        def from_rows(y):
            return y.reshape(bsz, h, ch, w).permute(0, 2, 1, 3)

        def from_cols(y):
            return y.reshape(bsz, w, ch, h).permute(0, 2, 3, 1)

        r_fwd, r_bwd = self._scan_both_ways(xr, dtr, Br, Cr)
        c_fwd, c_bwd = self._scan_both_ways(xc, dtc, Bc, Cc)
        outs = [from_rows(r_fwd), from_rows(r_bwd), from_cols(c_fwd), from_cols(c_bwd)]
        return self.dir_merge(torch.cat(outs, dim=1))


class SAMambaBlock(nn.Module):
    """SA-Mamba block with an internal residual.

    U  = SS2D(SiLU(W_x X)) * SiLU(W_z X)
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
