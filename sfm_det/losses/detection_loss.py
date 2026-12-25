"""Base set-prediction detection loss (Focal + L1 + GIoU + auxiliary decoder losses)."""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfm_det.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class DetectionLoss(nn.Module):
    """Focal classification + L1 box regression + GIoU overlap loss."""

    def __init__(
        self,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        lambda_cls: float = 2.0,
        lambda_l1: float = 5.0,
        lambda_giou: float = 2.0,
        noobj_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.lambda_cls = lambda_cls
        self.lambda_l1 = lambda_l1
        self.lambda_giou = lambda_giou
        self.noobj_weight = noobj_weight

    def _focal_loss(
        self,
        logits: torch.Tensor,
        target_onehot: torch.Tensor,
        matched_mask: torch.Tensor,
        num_boxes: float,
    ) -> torch.Tensor:
        probs = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, target_onehot, reduction="none")
        p_t = probs * target_onehot + (1.0 - probs) * (1.0 - target_onehot)
        alpha_t = self.focal_alpha * target_onehot + (1.0 - self.focal_alpha) * (1.0 - target_onehot)
        q_weight = torch.where(matched_mask.unsqueeze(-1), 1.0, self.noobj_weight)
        loss = q_weight * alpha_t * ((1.0 - p_t) ** self.focal_gamma) * ce
        return loss.sum() / max(num_boxes, 1.0)

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        bsz, num_q, num_cls = pred_logits.shape
        device = pred_logits.device
        target_onehot = torch.zeros((bsz, num_q, num_cls), device=device, dtype=pred_logits.dtype)
        matched_mask = torch.zeros((bsz, num_q), device=device, dtype=torch.bool)

        matched_pred_boxes = []
        matched_tgt_boxes = []
        num_matched = 0
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            num_matched += int(src_idx.numel())
            labels = targets[b]["labels"][tgt_idx]
            target_onehot[b, src_idx, labels] = 1.0
            matched_mask[b, src_idx] = True
            matched_pred_boxes.append(pred_boxes[b, src_idx])
            matched_tgt_boxes.append(targets[b]["boxes"][tgt_idx])

        num_boxes = float(max(num_matched, 1))
        loss_cls = self._focal_loss(pred_logits, target_onehot, matched_mask, num_boxes)

        if matched_pred_boxes:
            src_b = torch.cat(matched_pred_boxes, dim=0)
            tgt_b = torch.cat(matched_tgt_boxes, dim=0)
            loss_l1 = F.l1_loss(src_b, tgt_b, reduction="sum") / num_boxes
            giou = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_b), box_cxcywh_to_xyxy(tgt_b)))
            loss_giou = (1.0 - giou).sum() / num_boxes
        else:
            loss_l1 = pred_boxes.sum() * 0.0
            loss_giou = pred_boxes.sum() * 0.0

        total = self.lambda_cls * loss_cls + self.lambda_l1 * loss_l1 + self.lambda_giou * loss_giou
        return {
            "loss_det": total,
            "loss_cls": loss_cls,
            "loss_l1": loss_l1,
            "loss_giou": loss_giou,
        }
