"""Tests for sensor perturbations, the selective scan, evaluator metrics, and the fold t-test."""

import numpy as np
import torch

from sfm_det.data import PerturbationType, apply_sensor_perturbation
from sfm_det.engine import DetectionEvaluator, paired_fold_ttest
from sfm_det.modules.ssm_2d import selective_scan, selective_scan_reference


def test_all_perturbations():
    rgb = torch.rand(2, 3, 64, 64)
    ir = torch.rand(2, 1, 64, 64)
    for p in PerturbationType:
        r_out, i_out, v_ir = apply_sensor_perturbation(rgb, ir, p)
        assert r_out.shape == rgb.shape and i_out.shape == ir.shape
        if p == PerturbationType.IR_ABSENT_FLAG:
            assert v_ir == 0 and float(i_out.abs().sum()) == 0.0
        elif p == PerturbationType.IR_ABSENT_ZERO:
            assert v_ir == 1 and float(i_out.abs().sum()) == 0.0
        else:
            assert v_ir == 1


def test_ir_shift_magnitudes_match_p3_cells():
    ir = torch.zeros(1, 1, 64, 64)
    ir[0, 0, 0, 0] = 1.0
    _, s2, _ = apply_sensor_perturbation(torch.zeros(1, 3, 64, 64), ir, PerturbationType.IR_SHIFT_2)
    _, s4, _ = apply_sensor_perturbation(torch.zeros(1, 3, 64, 64), ir, PerturbationType.IR_SHIFT_4)
    assert s2[0, 0, 16, 16] == 1.0  # two P3 cells = 16 px
    assert s4[0, 0, 32, 32] == 1.0  # four P3 cells = 32 px


def test_parallel_scan_matches_sequential_reference():
    torch.manual_seed(0)
    bt, c, n, length = 3, 8, 16, 50
    x = torch.randn(bt, c, length)
    dt = torch.nn.functional.softplus(torch.randn(bt, c, length) - 1.0)
    b = torch.randn(bt, n, length)
    cm = torch.randn(bt, n, length)
    a = -torch.exp(torch.log(torch.arange(1, n + 1).float()).repeat(c, 1))
    d = torch.ones(c)
    y = selective_scan(x, dt, b, cm, a, d)
    y_ref = selective_scan_reference(x, dt, b, cm, a, d)
    assert torch.allclose(y, y_ref, rtol=1e-3, atol=1e-3)


def test_paired_fold_ttest():
    base = [70.0, 72.0, 74.0, 71.0, 73.0]
    prop = [75.0, 76.5, 79.0, 75.5, 78.0]
    s = paired_fold_ttest(base, prop)
    assert abs(s["baseline_mean"] - np.mean(base)) < 1e-9
    assert abs(s["delta_mean"] - (np.mean(prop) - np.mean(base))) < 1e-9
    assert s["t_stat"] > 0 and 0.0 < s["p_value"] < 0.01


def test_evaluator_perfect_prediction():
    ev = DetectionEvaluator(num_classes=3)
    gt_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    logits = torch.full((1, 1, 3), -10.0)
    logits[0, 0, 1] = 10.0
    ev.update(logits, gt_boxes, [{"boxes": gt_boxes[0], "labels": torch.tensor([1])}])
    res = ev.summarize()
    assert abs(res["AP50"] - 100.0) < 1e-4
    assert abs(res["AP50:95"] - 100.0) < 1e-4
