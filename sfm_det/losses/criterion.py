"""Full training criterion combining detection, auxiliary decoder, and epoch-scheduled cross-modal losses."""

from __future__ import annotations

from typing import Dict, List
import torch
import torch.nn as nn

from sfm_det.config import SFMConfig
from sfm_det.losses.cross_modal_loss import CrossModalLosses
from sfm_det.losses.detection_loss import DetectionLoss
from sfm_det.losses.matcher import HungarianMatcher


class SFMCriterion(nn.Module):
    """Full reliability-weighted detection and cross-modal objective.

    L = L_det + sum_{t=1}^{T-1} lambda_t L_aux^(t)
        + lambda_a(e) L_align + lambda_f(e) L_freq + lambda_r L_rel
    """

    def __init__(self, cfg: SFMConfig) -> None:
        super().__init__()
        self.cfg = cfg.loss
        self.matcher = HungarianMatcher(
            lambda_cls=cfg.loss.lambda_cls,
            lambda_l1=cfg.loss.lambda_l1,
            lambda_giou=cfg.loss.lambda_giou,
            focal_alpha=cfg.loss.focal_alpha,
            focal_gamma=cfg.loss.focal_gamma,
        )
        self.det_loss = DetectionLoss(
            focal_gamma=cfg.loss.focal_gamma,
            focal_alpha=cfg.loss.focal_alpha,
            lambda_cls=cfg.loss.lambda_cls,
            lambda_l1=cfg.loss.lambda_l1,
            lambda_giou=cfg.loss.lambda_giou,
        )
        self.cm_loss = CrossModalLosses(
            strides=cfg.backbone.strides,
            align_scope=cfg.loss.align_scope if cfg.loss.enable_align else "none",
            detach_reliability=cfg.loss.detach_reliability,
            uniform_align_weight=cfg.loss.uniform_align_weight,
            huber_delta=cfg.loss.huber_delta,
            align_eps=cfg.loss.align_eps,
            lambda_div=cfg.loss.lambda_div,
            freq_margin=cfg.loss.freq_margin,
        )

    @staticmethod
    def _ramp_weight(epoch: int, warmup: int, ramp_end: int, max_val: float) -> float:
        """Zero during warm-up (epochs <= warmup), then linear ramp to max_val up to ramp_end."""
        if epoch <= warmup:
            return 0.0
        if epoch >= ramp_end:
            return max_val
        progress = float(epoch - warmup) / float(max(ramp_end - warmup, 1))
        return max_val * progress

    def get_epoch_weights(self, epoch: int) -> Dict[str, float]:
        lam_a = (
            self._ramp_weight(epoch, self.cfg.align_warmup_epochs, self.cfg.align_ramp_end_epoch, self.cfg.lambda_align_max)
            if self.cfg.enable_align
            else 0.0
        )
        lam_f = (
            self._ramp_weight(epoch, self.cfg.freq_warmup_epochs, self.cfg.freq_ramp_end_epoch, self.cfg.lambda_freq_max)
            if self.cfg.enable_freq
            else 0.0
        )
        lam_r = self.cfg.lambda_rel if self.cfg.enable_rel else 0.0
        return {"lambda_a": lam_a, "lambda_f": lam_f, "lambda_r": lam_r}

    def forward(
        self,
        outputs: Dict[str, object],
        targets: List[Dict[str, torch.Tensor]],
        epoch: int = 15,
    ) -> Dict[str, torch.Tensor]:
        pred_logits: torch.Tensor = outputs["pred_logits"]
        pred_boxes: torch.Tensor = outputs["pred_boxes"]
        indices = self.matcher(pred_logits, pred_boxes, targets)

        det_dict = self.det_loss(pred_logits, pred_boxes, targets, indices)
        total = det_dict["loss_det"]

        # Intermediate auxiliary decoder losses reuse final-layer matching assignment
        aux_total = pred_logits.sum() * 0.0
        for aux_out in outputs.get("aux_outputs", []):
            aux_d = self.det_loss(aux_out["pred_logits"], aux_out["pred_boxes"], targets, indices)
            aux_total = aux_total + self.cfg.aux_decoder_weight * aux_d["loss_det"]
        total = total + aux_total

        weights = self.get_epoch_weights(epoch)
        faca_aux = outputs.get("faca_aux", {})
        input_size = outputs.get("input_size", (512, 640))

        loss_align, loss_rel = self.cm_loss.compute_alignment_and_reliability(
            faca_aux, pred_logits, targets, indices, input_size
        )
        loss_freq = self.cm_loss.compute_frequency_loss(faca_aux).to(device=pred_logits.device, dtype=pred_logits.dtype)

        total = (
            total
            + weights["lambda_a"] * loss_align
            + weights["lambda_f"] * loss_freq
            + weights["lambda_r"] * loss_rel
        )

        return {
            "loss_total": total,
            "loss_det": det_dict["loss_det"],
            "loss_aux": aux_total,
            "loss_align": loss_align,
            "loss_freq": loss_freq,
            "loss_rel": loss_rel,
        }
