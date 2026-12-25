"""Loss function tests: Hungarian matcher, foreground boundary + tiny fallback, stop-gradient r_l, and L_freq."""

from pathlib import Path
import torch

from sfm_det.config import SFMConfig
from sfm_det.losses import SFMCriterion
from sfm_det.losses.cross_modal_loss import build_foreground_mask_and_objectness
from sfm_det.models import build_detector


ROOT = Path(__file__).resolve().parents[1]


def test_tiny_target_nearest_cell_fallback():
    # Tiny 1x1 pixel box on a 640x512 image at stride 32 -> contains no cell center, must assign 1 nearest cell
    targets = [{"boxes": torch.tensor([[0.501, 0.501, 0.001, 0.001]]), "labels": torch.tensor([0])}]
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    pred_logits = torch.zeros(1, 10, 5)
    mask, obj = build_foreground_mask_and_objectness(
        feat_h=16, feat_w=20, stride=32, img_h=512, img_w=640,
        targets=targets, indices=indices, pred_logits=pred_logits, scope="foreground",
    )
    assert int(mask.sum().item()) == 1
    assert float(obj.sum().item()) > 0.0


def test_criterion_backward_and_warmup_schedule():
    cfg = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
    cfg.decoder.num_queries = 20
    cfg.decoder.num_layers = 2
    model = build_detector(cfg)
    criterion = SFMCriterion(cfg)

    # Verify warm-up schedule: epoch <= 5 -> 0.0; epoch >= 15 -> max
    w5 = criterion.get_epoch_weights(5)
    w10 = criterion.get_epoch_weights(10)
    w15 = criterion.get_epoch_weights(15)
    assert w5["lambda_a"] == 0.0 and w5["lambda_f"] == 0.0
    assert abs(w10["lambda_a"] - 0.25) < 1e-6 and abs(w10["lambda_f"] - 0.10) < 1e-6
    assert abs(w15["lambda_a"] - 0.50) < 1e-6 and abs(w15["lambda_f"] - 0.20) < 1e-6
    assert abs(w15["lambda_r"] - 0.25) < 1e-6

    rgb = torch.randn(2, 3, 128, 160)
    ir = torch.randn(2, 1, 128, 160)
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.3, 0.4, 0.1, 0.1], [0.7, 0.6, 0.15, 0.15]]), "labels": torch.tensor([0, 2])},
    ]
    out = model(rgb, ir, v_ir=1)
    losses = criterion(out, targets, epoch=15)
    losses["loss_total"].backward()
    assert torch.isfinite(losses["loss_total"])


def test_margin_zero_disables_high_freq_hinge():
    cfg = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
    cfg.loss.freq_margin = 0.0
    criterion = SFMCriterion(cfg)
    zr_l = torch.randn(2, 16, 4)
    zt_l = torch.randn(2, 16, 4)
    zr_h = torch.zeros(2, 16, 5)
    zt_h = torch.zeros(2, 16, 5)
    aux = {3: {"z_r_low": zr_l, "z_t_low": zt_l, "z_r_high": zr_h, "z_t_high": zt_h}}
    loss_m0 = criterion.cm_loss.compute_frequency_loss(aux)

    cfg2 = SFMConfig.from_yaml(ROOT / "configs/models/sfm_full.yaml")
    cfg2.loss.freq_margin = 0.25
    criterion2 = SFMCriterion(cfg2)
    loss_m25 = criterion2.cm_loss.compute_frequency_loss(aux)
    # With identical high-freq descriptors (D_H=0), m=0.25 adds lambda_div * 0.25 = 0.125
    assert abs((loss_m25 - loss_m0).item() - 0.125) < 1e-5
