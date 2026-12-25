"""Separable Dynamic Query Decoder and standard RT-DETR deformable decoder control."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


_PRIOR_BIAS = -math.log((1.0 - 0.01) / 0.01)  # focal-loss prior: initial foreground probability 0.01


def _init_cls_heads(*heads: nn.Module) -> None:
    for head in heads:
        for m in head.modules() if not isinstance(head, nn.Linear) else [head]:
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, _PRIOR_BIAS)


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


def _sample_local_windows(
    feat: torch.Tensor,
    ref_boxes: torch.Tensor,
    window_size: int = 7,
) -> torch.Tensor:
    """Sample contiguous K_w x K_w windows around each normalized (cx, cy, w, h) box.

    Returns tensor of shape (B, N_q, C, K_w, K_w).
    """
    bsz, ch, _, _ = feat.shape
    num_q = ref_boxes.shape[1]
    cx, cy, bw, bh = ref_boxes.unbind(-1)
    bw = bw.clamp(min=0.02)
    bh = bh.clamp(min=0.02)

    lin = torch.linspace(-0.5, 0.5, window_size, device=feat.device, dtype=feat.dtype)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # (K, K)
    # (B, N_q, K, K) in [0, 1] -> [-1, 1]
    xs = (cx[:, :, None, None] + bw[:, :, None, None] * gx[None, None, :, :]) * 2.0 - 1.0
    ys = (cy[:, :, None, None] + bh[:, :, None, None] * gy[None, None, :, :]) * 2.0 - 1.0
    grid = torch.stack([xs, ys], dim=-1).reshape(bsz, num_q * window_size, window_size, 2)
    sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.reshape(bsz, ch, num_q, window_size, window_size).permute(0, 2, 1, 3, 4)


class SepDynamicDecoderLayer(nn.Module):
    """Single separable dynamic filtering decoder layer with query MHSA, FFN, and box update."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        window_size: int = 7,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        self.kw = window_size * window_size

        # Dynamic depthwise spatial kernel k_i^d and pointwise projection k_i^p
        self.dw_kernel_gen = nn.Linear(hidden_dim, hidden_dim * self.kw)
        self.pw_kernel_gen = nn.Linear(hidden_dim, hidden_dim)
        self.scale_weights = nn.Linear(hidden_dim, 3)

        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.box_delta = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 4),
        )
        nn.init.zeros_(self.box_delta[-1].weight)
        nn.init.zeros_(self.box_delta[-1].bias)

    def forward(
        self,
        queries: torch.Tensor,
        ref_boxes: torch.Tensor,
        pyramid: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, num_q, dim = queries.shape
        alpha = torch.softmax(self.scale_weights(queries), dim=-1)  # (B, N_q, 3)

        # Dynamic depthwise spatial weights (B, N_q, C, K_w) and pointwise gate (B, N_q, C)
        k_d = self.dw_kernel_gen(queries).reshape(bsz, num_q, dim, self.kw)
        k_p = self.pw_kernel_gen(queries)

        context = torch.zeros_like(queries)
        for idx, feat in enumerate(pyramid):
            win = _sample_local_windows(feat, ref_boxes, self.window_size)  # (B, N_q, C, K, K)
            win_flat = win.flatten(3)                                       # (B, N_q, C, K_w)
            dw_out = (win_flat * k_d).sum(dim=-1)                           # (B, N_q, C)
            pw_out = dw_out * k_p                                           # separable channel interaction
            context = context + alpha[:, :, idx : idx + 1] * pw_out

        sa_out, _ = self.self_attn(queries, queries, queries, need_weights=False)
        h = self.norm1(queries + context + sa_out)
        q_next = self.norm2(h + self.ffn(h))

        delta_b = self.box_delta(q_next)
        b_next = torch.sigmoid(_inverse_sigmoid(ref_boxes) + delta_b)
        return q_next, b_next


class SepDynamicDecoder(nn.Module):
    """Six-layer separable dynamic query decoder with optional CUDA Graph capture."""

    def __init__(
        self,
        num_queries: int = 300,
        num_layers: int = 6,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        window_size: int = 7,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.window_size = window_size

        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid(),
        )

        self.layers = nn.ModuleList(
            [
                SepDynamicDecoderLayer(hidden_dim, num_heads, ffn_dim, window_size)
                for _ in range(num_layers)
            ]
        )
        self.cls_heads = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)])
        self.box_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True), nn.Linear(hidden_dim, 4))
                for _ in range(num_layers)
            ]
        )
        _init_cls_heads(self.enc_score_head, *self.cls_heads)

    def _select_top_queries(self, pyramid: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.cat([f.flatten(2).transpose(1, 2) for f in pyramid], dim=1)  # (B, S, C)
        scores = self.enc_score_head(tokens).max(dim=-1).values                     # (B, S)
        k = min(self.num_queries, tokens.shape[1])
        topk_idx = torch.topk(scores, k=k, dim=1).indices                           # (B, k)
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        q0 = torch.gather(tokens, dim=1, index=gather_idx)
        b0 = self.enc_box_head(q0)
        return q0, b0

    def forward(self, pyramid_dict: Dict[int, torch.Tensor]) -> Dict[str, object]:
        pyramid = [pyramid_dict[3], pyramid_dict[4], pyramid_dict[5]]
        q, b = self._select_top_queries(pyramid)

        aux_outputs: List[Dict[str, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            q, b = layer(q, b, pyramid)
            logits = self.cls_heads[idx](q)
            boxes = torch.sigmoid(_inverse_sigmoid(b) + self.box_heads[idx](q))
            if idx < self.num_layers - 1:
                aux_outputs.append({"pred_logits": logits, "pred_boxes": boxes})
            else:
                final_logits, final_boxes = logits, boxes

        return {
            "pred_logits": final_logits,
            "pred_boxes": final_boxes,
            "aux_outputs": aux_outputs,
        }


class RTDETRDeformableDecoder(nn.Module):
    """Standard RT-DETR multi-scale sparse deformable decoder control at matched N_q."""

    def __init__(
        self,
        num_queries: int = 300,
        num_layers: int = 6,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_points: int = 4,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_points = num_points

        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid(),
        )
        self.offset_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, num_heads * 3 * num_points * 2) for _ in range(num_layers)]
        )
        self.attn_weights = nn.ModuleList(
            [nn.Linear(hidden_dim, num_heads * 3 * num_points) for _ in range(num_layers)]
        )
        self.value_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.out_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.self_attns = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, ffn_dim), nn.SiLU(inplace=True), nn.Linear(ffn_dim, hidden_dim))
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.cls_heads = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)])
        self.box_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True), nn.Linear(hidden_dim, 4))
                for _ in range(num_layers)
            ]
        )
        _init_cls_heads(self.enc_score_head, *self.cls_heads)

    def forward(self, pyramid_dict: Dict[int, torch.Tensor]) -> Dict[str, object]:
        pyramid = [pyramid_dict[3], pyramid_dict[4], pyramid_dict[5]]
        tokens = torch.cat([f.flatten(2).transpose(1, 2) for f in pyramid], dim=1)
        scores = self.enc_score_head(tokens).max(dim=-1).values
        k = min(self.num_queries, tokens.shape[1])
        idx = torch.topk(scores, k=k, dim=1).indices
        q = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))
        b = self.enc_box_head(q)

        bsz, num_q, dim = q.shape
        head_dim = dim // self.num_heads
        aux_outputs: List[Dict[str, torch.Tensor]] = []

        for l_idx in range(self.num_layers):
            offsets = torch.tanh(self.offset_projs[l_idx](q)).reshape(
                bsz, num_q, self.num_heads, 3, self.num_points, 2
            )
            weights = torch.softmax(
                self.attn_weights[l_idx](q).reshape(bsz, num_q, self.num_heads, 3 * self.num_points), dim=-1
            ).reshape(bsz, num_q, self.num_heads, 3, self.num_points)

            agg = torch.zeros(bsz, num_q, self.num_heads, head_dim, device=q.device, dtype=q.dtype)
            for lvl, feat in enumerate(pyramid):
                fh, fw = feat.shape[-2:]
                feat_h = feat.reshape(bsz * self.num_heads, head_dim, fh, fw)
                ref_xy = b[:, :, None, None, :2] * 2.0 - 1.0
                # offsets[:, :, :, lvl, :, :] -> (B, N_q, H, P, 2) -> (B, H, N_q, P, 2)
                pts = (ref_xy + 0.25 * offsets[:, :, :, lvl, :, :]).permute(0, 2, 1, 3, 4).reshape(
                    bsz * self.num_heads, num_q, self.num_points, 2
                )
                sampled = F.grid_sample(feat_h, pts, mode="bilinear", padding_mode="border", align_corners=False)
                sampled = sampled.reshape(bsz, self.num_heads, head_dim, num_q, self.num_points)
                sampled = sampled.permute(0, 3, 1, 4, 2)  # (B, N_q, H, P, Dh)
                agg = agg + (sampled * weights[:, :, :, lvl, :, None]).sum(dim=3)

            cross = self.out_projs[l_idx](agg.reshape(bsz, num_q, dim))
            sa_out, _ = self.self_attns[l_idx](q, q, q, need_weights=False)
            h = self.norms1[l_idx](q + cross + sa_out)
            q = self.norms2[l_idx](h + self.ffns[l_idx](h))

            logits = self.cls_heads[l_idx](q)
            b = torch.sigmoid(_inverse_sigmoid(b) + self.box_heads[l_idx](q))
            if l_idx < self.num_layers - 1:
                aux_outputs.append({"pred_logits": logits, "pred_boxes": b})
            else:
                final_logits, final_boxes = logits, b

        return {"pred_logits": final_logits, "pred_boxes": final_boxes, "aux_outputs": aux_outputs}
