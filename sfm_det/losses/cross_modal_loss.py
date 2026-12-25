"""Cross-modal alignment, frequency diversity, and reliability supervision losses."""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfm_det.utils.box_ops import box_cxcywh_to_xyxy


def build_foreground_mask_and_objectness(
    feat_h: int,
    feat_w: int,
    stride: int,
    img_h: int,
    img_w: int,
    targets: List[Dict[str, torch.Tensor]],
    indices: List[Tuple[torch.Tensor, torch.Tensor]],
    pred_logits: torch.Tensor,
    scope: str = "foreground",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-level foreground cell mask U_l and detached matched-query objectness s_obj(u).

    Boundary rule:
      - Cell (x, y) at stride s_l belongs to U_l iff its center ((x+0.5)*s_l, (y+0.5)*s_l)
        falls inside or on the boundary of a matched GT box [x1, x2] x [y1, y2].
      - For tiny targets whose GT box contains no cell center at level l, the single cell
        nearest to the box center is assigned to U_l so every matched target contributes >=1 cell.
    """
    bsz = len(targets)
    device = pred_logits.device
    dtype = pred_logits.dtype

    if scope == "all":
        mask = torch.ones((bsz, 1, feat_h, feat_w), device=device, dtype=dtype)
        obj = torch.ones((bsz, 1, feat_h, feat_w), device=device, dtype=dtype)
        return mask, obj

    mask = torch.zeros((bsz, 1, feat_h, feat_w), device=device, dtype=dtype)
    obj = torch.zeros((bsz, 1, feat_h, feat_w), device=device, dtype=dtype)

    if scope == "none":
        return mask, obj

    yy = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * float(stride)
    xx = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * float(stride)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")  # (H, W)

    probs = pred_logits.detach().sigmoid().max(dim=-1).values  # (B, N_q), detached s_obj

    for b, (src_idx, tgt_idx) in enumerate(indices):
        if src_idx.numel() == 0:
            continue
        gt_xyxy = box_cxcywh_to_xyxy(targets[b]["boxes"][tgt_idx])  # normalized [0, 1]
        gt_px = gt_xyxy.clone()
        gt_px[:, [0, 2]] *= float(img_w)
        gt_px[:, [1, 3]] *= float(img_h)
        q_scores = probs[b, src_idx]

        for m_idx in range(gt_px.shape[0]):
            x1, y1, x2, y2 = gt_px[m_idx]
            inside = (grid_x >= x1) & (grid_x <= x2) & (grid_y >= y1) & (grid_y <= y2)
            if not inside.any():
                # Nearest-cell fallback for tiny targets
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                nx = int(torch.clamp(torch.floor(cx / stride), 0, feat_w - 1).item())
                ny = int(torch.clamp(torch.floor(cy / stride), 0, feat_h - 1).item())
                inside[ny, nx] = True
            score_val = q_scores[m_idx].clamp(min=0.05)
            mask[b, 0] = torch.maximum(mask[b, 0], inside.to(dtype))
            obj[b, 0] = torch.where(inside, torch.maximum(obj[b, 0], score_val), obj[b, 0])

    return mask, obj


class CrossModalLosses(nn.Module):
    """Implements L_align (reliability-weighted foreground alignment), L_freq, and L_rel."""

    def __init__(
        self,
        strides: Tuple[int, int, int] = (8, 16, 32),
        align_scope: str = "foreground",
        detach_reliability: bool = True,
        uniform_align_weight: bool = False,
        huber_delta: float = 0.1,
        align_eps: float = 1e-6,
        lambda_div: float = 0.5,
        freq_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.strides = {3: strides[0], 4: strides[1], 5: strides[2]}
        self.align_scope = align_scope
        self.detach_reliability = detach_reliability
        self.uniform_align_weight = uniform_align_weight
        self.huber_delta = huber_delta
        self.align_eps = align_eps
        self.lambda_div = lambda_div
        self.freq_margin = freq_margin

    def compute_alignment_and_reliability(
        self,
        faca_aux: Dict[int, Dict[str, torch.Tensor]],
        pred_logits: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        input_size: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = pred_logits.device
        dtype = pred_logits.dtype
        img_h, img_w = input_size

        align_num = torch.tensor(0.0, device=device, dtype=dtype)
        align_den = torch.tensor(0.0, device=device, dtype=dtype)
        rel_losses = []

        for lvl, aux in faca_aux.items():
            if "v_feat" not in aux or "t_tilde" not in aux or "r_l" not in aux:
                continue
            v_norm = F.normalize(aux["v_feat"], p=2, dim=1)
            t_norm = F.normalize(aux["t_tilde"], p=2, dim=1)
            cos_sim = (v_norm * t_norm).sum(dim=1, keepdim=True)  # (B, 1, H, W) in [-1, 1]
            r_l = aux["r_l"]

            # L_rel: BCE between r_l and detached local agreement target in [0, 1].
            # Computed in float32 outside autocast (BCE on probabilities is not autocast-safe).
            agree_target = ((cos_sim.detach() + 1.0) * 0.5).clamp(0.0, 1.0)
            with torch.autocast(device_type=r_l.device.type, enabled=False):
                rel_losses.append(F.binary_cross_entropy(
                    r_l.float().clamp(1e-6, 1.0 - 1e-6), agree_target.float()))

            # L_align over U_l
            if self.align_scope != "none":
                _, _, fh, fw = v_norm.shape
                fg_mask, s_obj = build_foreground_mask_and_objectness(
                    fh, fw, self.strides[lvl], img_h, img_w, targets, indices, pred_logits, scope=self.align_scope
                )
                if self.uniform_align_weight:
                    w_l = fg_mask
                else:
                    r_w = r_l.detach() if self.detach_reliability else r_l
                    w_l = fg_mask * r_w * s_obj.detach()
                dist = (1.0 - cos_sim).clamp(min=0.0)
                huber = F.huber_loss(dist, torch.zeros_like(dist), reduction="none", delta=self.huber_delta)
                align_num = align_num + (w_l * huber).sum()
                align_den = align_den + w_l.sum()

        loss_align = align_num / (align_den + self.align_eps) if self.align_scope != "none" else torch.tensor(0.0, device=device, dtype=dtype)
        loss_rel = torch.stack(rel_losses).mean() if rel_losses else torch.tensor(0.0, device=device, dtype=dtype)
        return loss_align, loss_rel

    def compute_frequency_loss(self, faca_aux: Dict[int, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """L_freq = D_L + lambda_div * max(0, m - D_H). Setting m=0 turns off the high-frequency hinge."""
        losses = []
        for aux in faca_aux.values():
            if "z_r_low" not in aux or "z_t_low" not in aux:
                continue
            zr_l = F.normalize(aux["z_r_low"], p=2, dim=1)
            zt_l = F.normalize(aux["z_t_low"], p=2, dim=1)
            d_low = (zr_l - zt_l).abs().mean()

            if self.freq_margin > 0.0 and aux["z_r_high"].shape[-1] > 0:
                d_high = (aux["z_r_high"] - aux["z_t_high"]).abs().mean()
                hinge = F.relu(self.freq_margin - d_high)
                losses.append(d_low + self.lambda_div * hinge)
            else:
                losses.append(d_low)

        if not losses:
            return torch.tensor(0.0)
        return torch.stack(losses).mean()
