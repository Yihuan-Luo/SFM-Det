"""COCO-style macro AP evaluator, 10-threshold AP-vs-IoU readout, and VEDAI paired t-test."""

from __future__ import annotations

from math import sqrt
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats
import torch

from sfm_det.utils.box_ops import box_cxcywh_to_xyxy, box_iou


IOU_THRESHOLDS: Tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated average precision (matches pycocotools)."""
    if recalls.size == 0 or not np.any(precisions > 0.0):
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    r_grid = np.linspace(0.0, 1.0, 101)
    ap = np.mean([mpre[mrec >= r].max() if np.any(mrec >= r) else 0.0 for r in r_grid])
    return float(ap)


class DetectionEvaluator:
    """Accumulates predictions and targets to compute AP50, AP75, AP50:95, AR100, and AP-vs-IoU."""

    def __init__(self, num_classes: int, max_dets: int = 100) -> None:
        self.num_classes = num_classes
        self.max_dets = max_dets
        self.preds: List[Dict[str, torch.Tensor]] = []
        self.gts: List[Dict[str, torch.Tensor]] = []

    def update(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> None:
        probs = pred_logits.detach().cpu().sigmoid()  # (B, N_q, C)
        boxes = box_cxcywh_to_xyxy(pred_boxes.detach().cpu())
        for b in range(probs.shape[0]):
            scores, labels = probs[b].max(dim=-1)
            order = torch.argsort(scores, descending=True)[: self.max_dets]
            self.preds.append({"boxes": boxes[b, order], "scores": scores[order], "labels": labels[order]})
            gt_b = box_cxcywh_to_xyxy(targets[b]["boxes"].detach().cpu())
            gt_l = targets[b]["labels"].detach().cpu()
            self.gts.append({"boxes": gt_b, "labels": gt_l})

    def _ap_at_iou(self, iou_thr: float) -> Tuple[float, float]:
        class_aps = []
        class_recalls = []
        for c in range(self.num_classes):
            all_scores = []
            all_tp = []
            total_gt = 0
            for pred, gt in zip(self.preds, self.gts):
                p_mask = pred["labels"] == c
                g_mask = gt["labels"] == c
                p_boxes = pred["boxes"][p_mask]
                p_scores = pred["scores"][p_mask]
                g_boxes = gt["boxes"][g_mask]
                total_gt += int(g_boxes.shape[0])

                matched_gt = torch.zeros(g_boxes.shape[0], dtype=torch.bool)
                if p_boxes.shape[0] == 0:
                    continue
                order = torch.argsort(p_scores, descending=True)
                p_boxes = p_boxes[order]
                p_scores = p_scores[order]

                if g_boxes.shape[0] > 0:
                    ious, _ = box_iou(p_boxes, g_boxes)
                else:
                    ious = torch.zeros((p_boxes.shape[0], 0))

                for i in range(p_boxes.shape[0]):
                    all_scores.append(float(p_scores[i].item()))
                    if g_boxes.shape[0] == 0:
                        all_tp.append(0.0)
                        continue
                    # Mask already-matched ground truths before selecting best IoU (matches pycocotools)
                    cand_ious = ious[i].masked_fill(matched_gt, -1.0)
                    best_iou, best_j = cand_ious.max(dim=0)
                    if best_iou >= iou_thr:
                        matched_gt[best_j] = True
                        all_tp.append(1.0)
                    else:
                        all_tp.append(0.0)

            if total_gt == 0:
                continue
            if not all_scores:
                class_aps.append(0.0)
                class_recalls.append(0.0)
                continue

            order = np.argsort(-np.asarray(all_scores))
            tp = np.asarray(all_tp)[order]
            fp = 1.0 - tp
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / max(total_gt, 1)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            class_aps.append(_compute_ap_101(recalls, precisions))
            class_recalls.append(float(recalls[-1]))

        mean_ap = 100.0 * float(np.mean(class_aps)) if class_aps else 0.0
        mean_rec = 100.0 * float(np.mean(class_recalls)) if class_recalls else 0.0
        return mean_ap, mean_rec

    def summarize(self) -> Dict[str, float]:
        per_iou: Dict[str, float] = {}
        aps = []
        recs = []
        for thr in IOU_THRESHOLDS:
            ap, rec = self._ap_at_iou(thr)
            per_iou[f"AP{int(round(thr * 100))}"] = ap
            aps.append(ap)
            recs.append(rec)
        result = {
            "AP50:95": float(np.mean(aps)),
            "AP50": per_iou["AP50"],
            "AP75": per_iou["AP75"],
            "AR100": float(np.mean(recs)),
        }
        result.update(per_iou)
        return result


def paired_fold_ttest(
    baseline_folds: Sequence[float],
    proposed_folds: Sequence[float],
) -> Dict[str, float]:
    """Compute unweighted fold means, sample stds, paired gain, and two-sided paired t-test."""
    b = np.asarray(baseline_folds, dtype=np.float64)
    p = np.asarray(proposed_folds, dtype=np.float64)
    diff = p - b
    t_stat, p_val = stats.ttest_rel(p, b)
    return {
        "baseline_mean": float(b.mean()),
        "baseline_std": float(b.std(ddof=1)),
        "proposed_mean": float(p.mean()),
        "proposed_std": float(p.std(ddof=1)),
        "delta_mean": float(diff.mean()),
        "delta_std": float(diff.std(ddof=1)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }
