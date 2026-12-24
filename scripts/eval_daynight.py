"""Inference-only DroneVehicle daytime/nighttime split evaluation and constant gate-flooring control."""

from __future__ import annotations

import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn
from sfm_det.engine import DetectionEvaluator
from sfm_det.models import build_detector


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate daytime vs. nighttime splits and gate-flooring control")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--gate-floor", type=float, default=0.35)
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

    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=paired_collate_fn)

    for label, g_floor in [("Standard gate r_l", None), (f"Floored gate max(r_l, {args.gate_floor})", args.gate_floor)]:
        eval_day = DetectionEvaluator(cfg.decoder.num_classes)
        eval_night = DetectionEvaluator(cfg.decoder.num_classes)
        eval_all = DetectionEvaluator(cfg.decoder.num_classes)
        with torch.inference_mode():
            for rgb, ir, targets in loader:
                out = model(rgb.to(device), ir.to(device), v_ir=1, gate_floor=g_floor)
                eval_all.update(out["pred_logits"], out["pred_boxes"], targets)
                for b, t in enumerate(targets):
                    ev = eval_night if t.get("illumination") == "night" else eval_day
                    ev.update(out["pred_logits"][b : b + 1], out["pred_boxes"][b : b + 1], [t])
        print(
            f"{label:32s} | Day AP50={eval_day.summarize()['AP50']:6.2f}% "
            f"| Night AP50={eval_night.summarize()['AP50']:6.2f}% "
            f"| Overall AP50={eval_all.summarize()['AP50']:6.2f}%"
        )


if __name__ == "__main__":
    main()
