"""Architecture and configuration tests for all detector variants, FACA modes, and controls."""

from pathlib import Path
import torch

from sfm_det.config import SFMConfig
from sfm_det.models import build_detector


ROOT = Path(__file__).resolve().parents[1]


def test_full_detector_forward_and_validity_flag():
    cfg = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
    cfg.decoder.num_queries = 30
    cfg.decoder.num_layers = 2
    model = build_detector(cfg).eval()

    rgb = torch.randn(2, 3, 128, 160)
    ir = torch.randn(2, 1, 128, 160)

    out_paired = model(rgb, ir, v_ir=1)
    assert out_paired["pred_logits"].shape == (2, 30, 5)
    assert out_paired["pred_boxes"].shape == (2, 30, 4)
    assert len(out_paired["aux_outputs"]) == 1
    assert set(out_paired["faca_aux"].keys()) == {3, 4, 5}

    # Validity flag v_ir=0 must ignore infrared input completely
    out_flag_a = model(rgb, ir, v_ir=0)
    out_flag_b = model(rgb, torch.randn_like(ir) * 100.0, v_ir=0)
    assert torch.allclose(out_flag_a["pred_logits"], out_flag_b["pred_logits"], atol=1e-6)


def test_gate_floor_control():
    cfg = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
    cfg.decoder.num_queries = 20
    cfg.decoder.num_layers = 1
    model = build_detector(cfg).eval()

    rgb = torch.randn(1, 3, 128, 160)
    ir = torch.randn(1, 1, 128, 160)
    out = model(rgb, ir, v_ir=1, gate_floor=0.35)
    for lvl in (3, 4, 5):
        r_l = out["faca_aux"][lvl]["r_l"]
        assert float(r_l.min().item()) >= 0.35 - 1e-6


def test_ablation_and_baseline_configs():
    cfg_paths = [
        "configs/models/paired_rtdetr_concat.yaml",
        "configs/models/rtdetr_r18_rgb.yaml",
        "configs/models/ablations/msm_only.yaml",
        "configs/models/ablations/faca_only.yaml",
        "configs/models/ablations/ccff_only.yaml",
        "configs/models/ablations/ccff_removed.yaml",
        "configs/models/ablations/faca_se.yaml",
        "configs/models/ablations/faca_eca.yaml",
    ]
    rgb = torch.randn(1, 3, 128, 160)
    ir = torch.randn(1, 1, 128, 160)
    for rel in cfg_paths:
        cfg = SFMConfig.from_yaml(ROOT / rel)
        cfg.decoder.num_queries = 16
        cfg.decoder.num_layers = 2
        model = build_detector(cfg).eval()
        out = model(rgb, ir, v_ir=1)
        assert out["pred_logits"].shape == (1, 16, 5), f"Shape mismatch in {rel}"
        assert out["pred_boxes"].shape == (1, 16, 4), f"Box shape mismatch in {rel}"


def test_dct_basis_counts():
    rgb = torch.randn(1, 3, 128, 160)
    ir = torch.randn(1, 1, 128, 160)
    for k in (1, 3, 5, 7, 9, 11):
        cfg = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
        cfg.faca.num_dct_bases = k
        cfg.decoder.num_queries = 16
        cfg.decoder.num_layers = 1
        model = build_detector(cfg).eval()
        out = model(rgb, ir, v_ir=1)
        assert out["pred_logits"].shape == (1, 16, 5)
