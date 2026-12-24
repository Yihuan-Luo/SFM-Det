"""Benchmark evaluation: AP50, AP75, AP50:95, AR100, 10-threshold AP-vs-IoU, and VEDAI 10-fold t-test."""

from __future__ import annotations

import argparse
import json
import yaml
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn
from sfm_det.engine import DetectionEvaluator, paired_fold_ttest
from sfm_det.models import build_detector


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained checkpoint on aerial RGB-IR benchmarks")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/rgbtdroneperson.yaml")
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
        ds = SyntheticRGBIRDataset(num_samples=6, height=128, width=160, num_classes=cfg.decoder.num_classes)
    else:
        tf = PairedAerialTransform(width=cfg.train.input_width, height=cfg.train.input_height, is_train=False)
        ds = PairedRGBIRDataset(ds_cfg["root"], split=ds_cfg["splits"]["test"], transform=tf)

    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=paired_collate_fn)
    evaluator = DetectionEvaluator(num_classes=cfg.decoder.num_classes)
    with torch.inference_mode():
        for rgb, ir, targets in loader:
            out = model(rgb.to(device), ir.to(device), v_ir=1)
            evaluator.update(out["pred_logits"], out["pred_boxes"], targets)

    summary = evaluator.summarize()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
