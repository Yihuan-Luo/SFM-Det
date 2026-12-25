"""Tests for sensor perturbations, evaluator metrics, VEDAI paired t-test, and CSV consistency."""

import csv
from pathlib import Path
import numpy as np
import torch

from sfm_det.data import PerturbationType, apply_sensor_perturbation
from sfm_det.engine import DetectionEvaluator, paired_fold_ttest


ROOT = Path(__file__).resolve().parents[1]


def test_all_perturbations():
    rgb = torch.rand(2, 3, 64, 64)
    ir = torch.rand(2, 1, 64, 64)
    for p in PerturbationType:
        r_out, i_out, v_ir = apply_sensor_perturbation(rgb, ir, p)
        assert r_out.shape == rgb.shape and i_out.shape == ir.shape
        if p == PerturbationType.IR_ABSENT_FLAG:
            assert v_ir == 0 and float(i_out.abs().sum().item()) == 0.0
        elif p == PerturbationType.IR_ABSENT_ZERO:
            assert v_ir == 1 and float(i_out.abs().sum().item()) == 0.0
        else:
            assert v_ir == 1


def test_vedai_csv_and_paired_ttest():
    path = ROOT / "results/vedai512_ten_fold.csv"
    base, prop = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base.append(float(row["paired_rtdetr_concat_ap50"]))
            prop.append(float(row["proposed_ap50"]))
    stats = paired_fold_ttest(base, prop)
    assert abs(stats["baseline_mean"] - 75.00) < 1e-6
    assert abs(stats["proposed_mean"] - 82.10) < 1e-6
    assert abs(stats["delta_mean"] - 7.10) < 1e-6
    assert stats["p_value"] < 1e-7


def test_rgbtdp_iou_csv_exact_mean():
    path = ROOT / "results/rgbtdroneperson_ap_vs_iou.csv"
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        vals = [float(row[f"AP{t}"]) for t in range(50, 100, 5)]
        assert abs(float(np.mean(vals)) - float(row["AP50_95"])) < 1e-6
        assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))


def test_evaluator_perfect_prediction():
    ev = DetectionEvaluator(num_classes=3)
    gt_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    logits = torch.full((1, 1, 3), -10.0)
    logits[0, 0, 1] = 10.0
    ev.update(logits, gt_boxes, [{"boxes": gt_boxes[0], "labels": torch.tensor([1])}])
    res = ev.summarize()
    assert abs(res["AP50"] - 100.0) < 1e-4
    assert abs(res["AP50:95"] - 100.0) < 1e-4


def test_evaluator_non_overlapping_and_adjacent_targets():
    # Case 1: completely non-overlapping prediction must yield exactly 0.00% AP50
    ev0 = DetectionEvaluator(num_classes=2)
    gt = torch.tensor([[[0.15, 0.15, 0.10, 0.10]]])
    pr = torch.tensor([[[0.85, 0.85, 0.10, 0.10]]])
    logits = torch.tensor([[[-10.0, 10.0]]])
    ev0.update(logits, pr, [{"boxes": gt[0], "labels": torch.tensor([1])}])
    assert abs(ev0.summarize()["AP50"] - 0.0) < 1e-6

    # Case 2: two adjacent overlapping GTs; second pred overlaps both and must match the unmatched GT -> 100.00%
    ev2 = DetectionEvaluator(num_classes=2)
    gt2 = torch.tensor([[[0.50, 0.50, 0.20, 0.20], [0.55, 0.50, 0.20, 0.20]]])
    pr2 = torch.tensor([[[0.50, 0.50, 0.20, 0.20], [0.51, 0.50, 0.20, 0.20]]])
    logits2 = torch.tensor([[[-10.0, 10.0], [-10.0, 8.0]]])
    ev2.update(logits2, pr2, [{"boxes": gt2[0], "labels": torch.tensor([1, 1])}])
    assert abs(ev2.summarize()["AP50"] - 100.0) < 1e-4
