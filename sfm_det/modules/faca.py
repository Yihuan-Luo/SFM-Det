"""Frequency-Aware Cross-modal Aggregator (FACA) with offset sampling, validity flag, and gate flooring."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfm_det.modules.dct_descriptors import build_channel_descriptor


class FACA(nn.Module):
    """Frequency-Aware Cross-modal Aggregator at a single pyramid level.

    Supports:
      - Learned backward spatial offsets Delta_l capped at max_offset_cells (default 4).
      - Agreement gate r_l in [0, 1] with optional inference-time floor max(r_l, gate_floor).
      - Channel-frequency attention (FCA) using DCT, SE, or ECA descriptors.
      - Reduced-resolution bidirectional cross-attention A_{R<-T}, A_{T<-R}.
      - Binary modality-validity flag v_ir in {0, 1} for clean IR-absent fallback.
      - Ablation modes: "full", "concat", "spatial_only", "freq_only".
    """

    def __init__(
        self,
        channels: int = 256,
        fusion_mode: str = "full",
        descriptor_type: str = "dct",
        num_dct_bases: int = 9,
        dct_low_freqs: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1)),
        dct_high_freqs: Tuple[Tuple[int, int], ...] = ((0, 2), (2, 0), (1, 2), (2, 1), (2, 2)),
        max_offset_cells: float = 4.0,
        lambda_vis: float = 0.5,
        lambda_ir: float = 0.5,
        kv_pool_stride: int = 4,
        gate_floor: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.fusion_mode = fusion_mode
        self.max_offset_cells = max_offset_cells
        self.lambda_vis = lambda_vis
        self.lambda_ir = lambda_ir
        self.kv_pool_stride = kv_pool_stride
        self.gate_floor = gate_floor

        if fusion_mode == "concat":
            self.concat_proj = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            )
            return

        # Offset predictor + agreement gate r_l
        self.offset_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 3, 3, padding=1),
        )
        nn.init.zeros_(self.offset_net[-1].weight)
        nn.init.zeros_(self.offset_net[-1].bias)

        # Frequency-channel descriptor & gate MLP: [z^R, z^T, |z^R - z^T|] -> g_c
        self.descriptor = build_channel_descriptor(
            descriptor_type=descriptor_type,
            channels=channels,
            num_dct_bases=num_dct_bases,
            low_freqs=dct_low_freqs,
            high_freqs=dct_high_freqs,
        )
        desc_dim = self.descriptor.num_bases * 3
        self.freq_mlp = nn.Sequential(
            nn.Linear(desc_dim, max(desc_dim * 2, 16)),
            nn.SiLU(inplace=True),
            nn.Linear(max(desc_dim * 2, 16), 1),
            nn.Sigmoid(),
        )

        # Spatial gate a_l^sp
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid(),
        )

        # Reduced-dimension bidirectional cross-attention
        attn_dim = max(channels // 2, 64)
        self.attn_dim = attn_dim
        self.q_r = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.k_t = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.v_t = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.out_rt = nn.Conv2d(attn_dim, channels, 1, bias=False)

        self.q_t = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.k_r = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.v_r = nn.Conv2d(channels, attn_dim, 1, bias=False)
        self.out_tr = nn.Conv2d(attn_dim, channels, 1, bias=False)

        # Final pointwise fusion projection PW(H_l)
        self.fuse_pw = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def _backward_sample(self, feat: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Backward bilinear sampling T_tilde(u) = sample(T, u + delta(u))."""
        bsz, _, h, w = feat.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=feat.device, dtype=feat.dtype),
            torch.arange(w, device=feat.device, dtype=feat.dtype),
            indexing="ij",
        )
        grid_x = xx.unsqueeze(0).expand(bsz, -1, -1) + delta[:, 0, :, :]
        grid_y = yy.unsqueeze(0).expand(bsz, -1, -1) + delta[:, 1, :, :]
        norm_x = 2.0 * grid_x / max(w - 1, 1) - 1.0
        norm_y = 2.0 * grid_y / max(h - 1, 1) - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1)
        return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def _cross_attend(
        self,
        q_map: torch.Tensor,
        kv_map: torch.Tensor,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        out_proj: nn.Module,
    ) -> torch.Tensor:
        bsz, _, h, w = q_map.shape
        q = q_proj(q_map).flatten(2).transpose(1, 2)  # (B, HW, D)
        stride = self.kv_pool_stride
        if min(h, w) > stride:
            kv_pooled = F.avg_pool2d(kv_map, kernel_size=stride, stride=stride)
        else:
            kv_pooled = kv_map
        k = k_proj(kv_pooled).flatten(2)                  # (B, D, hw)
        v = v_proj(kv_pooled).flatten(2).transpose(1, 2)  # (B, hw, D)
        attn = torch.softmax(torch.bmm(q, k) / (self.attn_dim ** 0.5), dim=-1)
        out = torch.bmm(attn, v).transpose(1, 2).reshape(bsz, self.attn_dim, h, w)
        return out_proj(out)

    def forward(
        self,
        v_feat: torch.Tensor,
        t_feat: torch.Tensor,
        v_ir: int = 1,
        gate_floor: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Fuse visible and infrared features at a matched pyramid level.

        Args:
            v_feat: Visible feature map V_l of shape (B, C, H, W).
            t_feat: Infrared feature map T_l of shape (B, C, H, W).
            v_ir: Binary modality-validity flag (1 = paired IR valid, 0 = IR absent fallback).
            gate_floor: Optional override for constant gate flooring max(r_l, gate_floor).
        """
        aux: Dict[str, torch.Tensor] = {}

        if self.fusion_mode == "concat":
            if v_ir == 0:
                t_feat = torch.zeros_like(t_feat)
            fused = self.concat_proj(torch.cat([v_feat, t_feat], dim=1))
            return fused, aux

        # Explicit IR-absent fallback via validity flag v_ir = 0
        if v_ir == 0:
            zeros = torch.zeros_like(v_feat)
            h_l = torch.cat([v_feat, zeros, zeros, zeros], dim=1)
            fused = self.fuse_pw(h_l) + self.lambda_vis * v_feat
            aux["r_l"] = torch.zeros(v_feat.shape[0], 1, v_feat.shape[2], v_feat.shape[3], device=v_feat.device, dtype=v_feat.dtype)
            return fused, aux

        # Offset and agreement gate prediction
        off_gate = self.offset_net(torch.cat([v_feat, t_feat], dim=1))
        delta_l = self.max_offset_cells * torch.tanh(off_gate[:, :2, :, :])
        r_l = torch.sigmoid(off_gate[:, 2:3, :, :])

        # Optional inference-time constant gate floor control
        floor_val = self.gate_floor if gate_floor is None else gate_floor
        if floor_val is not None:
            r_l = torch.clamp(r_l, min=float(floor_val))

        t_tilde = self._backward_sample(t_feat, delta_l)

        # Frequency-channel descriptors & channel gate g_c
        z_r, z_r_low, z_r_high = self.descriptor(v_feat)
        z_t, z_t_low, z_t_high = self.descriptor(t_tilde)
        if self.fusion_mode == "spatial_only":
            g_c = torch.full((v_feat.shape[0], self.channels, 1, 1), 0.5, device=v_feat.device, dtype=v_feat.dtype)
        else:
            desc_cat = torch.cat([z_r, z_t, (z_r - z_t).abs()], dim=-1)  # (B, C, 3K)
            g_c = self.freq_mlp(desc_cat).unsqueeze(-1)                  # (B, C, 1, 1)

        # Spatial gate a_l^sp
        if self.fusion_mode == "freq_only":
            a_sp = torch.ones((v_feat.shape[0], 1, v_feat.shape[2], v_feat.shape[3]), device=v_feat.device, dtype=v_feat.dtype)
        else:
            a_sp = self.spatial_gate(torch.cat([v_feat, t_tilde], dim=1))

        # Bidirectional cross-attention
        a_rt = self._cross_attend(g_c * v_feat, r_l * t_tilde, self.q_r, self.k_t, self.v_t, self.out_rt)
        a_tr = self._cross_attend((1.0 - g_c) * t_tilde, v_feat, self.q_t, self.k_r, self.v_r, self.out_tr)

        h_l = torch.cat([v_feat, t_tilde, g_c * a_sp * a_rt, (1.0 - g_c) * a_sp * a_tr], dim=1)
        fused = self.fuse_pw(h_l) + self.lambda_vis * v_feat + self.lambda_ir * (r_l * t_tilde)

        aux.update(
            {
                "v_feat": v_feat,
                "t_tilde": t_tilde,
                "delta_l": delta_l,
                "r_l": r_l,
                "g_c": g_c,
                "a_sp": a_sp,
                "z_r_low": z_r_low,
                "z_t_low": z_t_low,
                "z_r_high": z_r_high,
                "z_t_high": z_t_high,
            }
        )
        return fused, aux
