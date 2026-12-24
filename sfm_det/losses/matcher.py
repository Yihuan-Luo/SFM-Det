"""Bipartite Hungarian matching for set-prediction object detection."""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from sfm_det.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """Computes minimum-cost one-to-one assignment between N_q predictions and M targets.

    C_ij = lambda_cls * C_cls(p_i, c_j) + lambda_l1 * ||b_hat_i - b_j||_1 + lambda_giou * (1 - GIoU(b_hat_i, b_j))
    """

    def __init__(
        self,
        lambda_cls: float = 2.0,
        lambda_l1: float = 5.0,
        lambda_giou: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_l1 = lambda_l1
        self.lambda_giou = lambda_giou
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        bsz, num_q, _ = pred_logits.shape
        out_probs = pred_logits.sigmoid()  # (B, N_q, C)
        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for b in range(bsz):
            tgt_labels = targets[b]["labels"]
            tgt_boxes = targets[b]["boxes"]
            if tgt_labels.numel() == 0:
                empty = torch.empty(0, dtype=torch.int64, device=pred_logits.device)
                indices.append((empty, empty))
                continue

            probs = out_probs[b]  # (N_q, C)
            pos_cost = self.focal_alpha * ((1.0 - probs) ** self.focal_gamma) * (-torch.log(probs.clamp(min=1e-8)))
            neg_cost = (1.0 - self.focal_alpha) * (probs ** self.focal_gamma) * (-torch.log((1.0 - probs).clamp(min=1e-8)))
            cost_cls = pos_cost[:, tgt_labels] - neg_cost[:, tgt_labels]

            cost_l1 = torch.cdist(pred_boxes[b], tgt_boxes, p=1)
            cost_giou = 1.0 - generalized_box_iou(
                box_cxcywh_to_xyxy(pred_boxes[b]),
                box_cxcywh_to_xyxy(tgt_boxes),
            )

            cost = self.lambda_cls * cost_cls + self.lambda_l1 * cost_l1 + self.lambda_giou * cost_giou
            row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
            indices.append(
                (
                    torch.as_tensor(row_ind, dtype=torch.int64, device=pred_logits.device),
                    torch.as_tensor(col_ind, dtype=torch.int64, device=pred_logits.device),
                )
            )
        return indices
