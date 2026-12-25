"""Unified evaluator bridge for QFDet* (mmdet-rgbtdroneperson) predictions on RGBTDronePerson & VTUAV-det."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import torch

from sfm_det.engine.evaluator import DetectionEvaluator
from sfm_det.utils.box_ops import box_xyxy_to_cxcywh


def evaluate_qfdet_predictions(
    coco_pred_json: str | Path,
    coco_gt_json: str | Path,
    num_classes: int = 3,
) -> Dict[str, float]:
    """Evaluate exported COCO-format QFDet* prediction JSON under this repository's unified evaluator."""
    with open(coco_gt_json, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(coco_pred_json, "r", encoding="utf-8") as f:
        preds_raw = json.load(f)

    img_wh = {img["id"]: (float(img["width"]), float(img["height"])) for img in gt_data["images"]}
    cat_ids = sorted([c["id"] for c in gt_data["categories"]])
    cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}

    gt_by_img: Dict[int, List[dict]] = {img_id: [] for img_id in img_wh}
    for ann in gt_data["annotations"]:
        if ann["image_id"] in gt_by_img:
            gt_by_img[ann["image_id"]].append(ann)

    pred_by_img: Dict[int, List[dict]] = {img_id: [] for img_id in img_wh}
    for p in preds_raw:
        if p["image_id"] in pred_by_img:
            pred_by_img[p["image_id"]].append(p)

    evaluator = DetectionEvaluator(num_classes=num_classes)
    for img_id, (w, h) in img_wh.items():
        gt_anns = gt_by_img[img_id]
        if gt_anns:
            g_xyxy = torch.tensor(
                [[a["bbox"][0] / w, a["bbox"][1] / h, (a["bbox"][0] + a["bbox"][2]) / w, (a["bbox"][1] + a["bbox"][3]) / h] for a in gt_anns],
                dtype=torch.float32,
            )
            g_boxes = box_xyxy_to_cxcywh(g_xyxy)
            g_labels = torch.tensor([cat_to_idx[a["category_id"]] for a in gt_anns], dtype=torch.int64)
        else:
            g_boxes = torch.zeros((0, 4), dtype=torch.float32)
            g_labels = torch.zeros((0,), dtype=torch.int64)

        p_anns = pred_by_img[img_id]
        if p_anns:
            p_xyxy = torch.tensor(
                [[a["bbox"][0] / w, a["bbox"][1] / h, (a["bbox"][0] + a["bbox"][2]) / w, (a["bbox"][1] + a["bbox"][3]) / h] for a in p_anns],
                dtype=torch.float32,
            )
            p_boxes = box_xyxy_to_cxcywh(p_xyxy).unsqueeze(0)
            p_logits = torch.full((1, len(p_anns), num_classes), -20.0, dtype=torch.float32)
            for idx, a in enumerate(p_anns):
                sc = min(max(float(a["score"]), 1e-5), 1.0 - 1e-5)
                p_logits[0, idx, cat_to_idx[a["category_id"]]] = float(torch.logit(torch.tensor(sc)).item())
        else:
            p_boxes = torch.zeros((1, 0, 4), dtype=torch.float32)
            p_logits = torch.zeros((1, 0, num_classes), dtype=torch.float32)

        evaluator.update(p_logits, p_boxes, [{"boxes": g_boxes, "labels": g_labels}])

    return evaluator.summarize()
