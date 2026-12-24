"""Inference-only sensor perturbation evaluation (dimming, noise, shifts, shuffled IR, zero-IR, flag-IR)."""

from __future__ import annotations

import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import (
    PairedAerialTransform,
    PairedRGBIRDataset,
    PerturbationType,
    SyntheticRGBIRDataset,
    apply_sensor_perturbation,
    paired_collate_fn,
)
from sfm_det.engine import DetectionEvaluator
from sfm_det.models import build_detector


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate fixed checkpoint across all sensor perturbation controls")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()

    cfg = SFMConfig.from_yaml(args.config)
    with open(args.dataset, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    cfg.decoder.num_classes = int(ds_cfg["num_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg).to(device).eval()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    if args.synthetic:
        ds = SyntheticRGBIRDataset(num_samples=4, height=128, width=160, num_classes=cfg.decoder.num_classes)
    else:
        tf = PairedAerialTransform(width=cfg.train.input_width, height=cfg.train.input_height, is_train=False)
        ds = PairedRGBIRDataset(ds_cfg["root"], split=ds_cfg["splits"]["test"], transform=tf)

    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=paired_collate_fn)

    for pert in PerturbationType:
        evaluator = DetectionEvaluator(num_classes=cfg.decoder.num_classes)
        with torch.inference_mode():
            for rgb, ir, targets in loader:
                rgb_p, ir_p, v_ir = apply_sensor_perturbation(rgb, ir, pert)
                out = model(rgb_p.to(device), ir_p.to(device), v_ir=v_ir)
                evaluator.update(out["pred_logits"], out["pred_boxes"], targets)
        res = evaluator.summarize()
        print(f"{pert.value:16s} | AP50={res['AP50']:6.2f}% | AP50:95={res['AP50:95']:6.2f}%")


if __name__ == "__main__":
    main()
