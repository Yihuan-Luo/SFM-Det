"""Training entry point supporting single-seed and multi-seed runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn
from sfm_det.engine import DetectionEvaluator, SFMTrainer
from sfm_det.models import build_detector
from sfm_det.utils import set_deterministic_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RGB-Infrared Aerial Object Detector")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--save-dir", type=str, default="runs/train")
    p.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic RGB-IR data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SFMConfig.from_yaml(args.config)
    with open(args.dataset, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)

    cfg.decoder.num_classes = int(ds_cfg["num_classes"])
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    set_deterministic_seed(args.seed)
    model = build_detector(cfg)

    if args.synthetic:
        train_ds = SyntheticRGBIRDataset(num_samples=8, height=128, width=160, num_classes=cfg.decoder.num_classes)
        val_ds = SyntheticRGBIRDataset(num_samples=4, height=128, width=160, num_classes=cfg.decoder.num_classes)
    else:
        t_train = PairedAerialTransform(
            width=cfg.train.input_width,
            height=cfg.train.input_height,
            hflip_prob=cfg.train.hflip_prob,
            scale_jitter=cfg.train.scale_jitter,
            rgb_photometric_jitter=cfg.train.rgb_photometric_jitter,
            is_train=True,
        )
        t_val = PairedAerialTransform(
            width=cfg.train.input_width,
            height=cfg.train.input_height,
            is_train=False,
        )
        train_ds = PairedRGBIRDataset(ds_cfg["root"], split=ds_cfg["splits"]["train"], transform=t_train)
        val_ds = PairedRGBIRDataset(ds_cfg["root"], split=ds_cfg["splits"]["val"], transform=t_val)

    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=paired_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=paired_collate_fn)

    save_dir = Path(args.save_dir) / f"{cfg.name}_seed{args.seed}"
    trainer = SFMTrainer(model, cfg, save_dir=save_dir)
    best_ap = -1.0

    for epoch in range(1, cfg.train.epochs + 1):
        losses = trainer.train_one_epoch(train_loader, epoch=epoch)
        evaluator = DetectionEvaluator(num_classes=cfg.decoder.num_classes)
        model.eval()
        with torch.inference_mode():
            for rgb, ir, targets in val_loader:
                out = model(rgb.to(trainer.device), ir.to(trainer.device), v_ir=1)
                evaluator.update(out["pred_logits"], out["pred_boxes"], targets)
        metrics = evaluator.summarize()
        val_ap = metrics["AP50:95"]
        if val_ap > best_ap:
            best_ap = val_ap
            trainer.save_checkpoint(save_dir / "best.pt", epoch, best_ap)
        print(
            f"[Epoch {epoch:02d}/{cfg.train.epochs}] "
            f"loss={losses['loss_total']:.4f} val_AP50:95={val_ap:.2f} val_AP50={metrics['AP50']:.2f}"
        )


if __name__ == "__main__":
    main()
