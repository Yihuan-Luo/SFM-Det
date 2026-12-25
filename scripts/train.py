"""Training entry point.

Examples:
  python scripts/train.py --config configs/models/sfm_full.yaml --dataset configs/datasets/dronevehicle.yaml
  python scripts/train.py --config configs/models/sfm_full.yaml --dataset configs/datasets/vedai512.yaml --fold 1
  python scripts/train.py --config configs/models/sfm_full.yaml --opts faca.num_dct_bases=5
  python scripts/train.py --config configs/models/sfm_full.yaml --synthetic --epochs 1 --batch-size 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn
from sfm_det.data.converters import build_holdout_val_split
from sfm_det.engine import DetectionEvaluator, SFMTrainer
from sfm_det.models import build_detector
from sfm_det.utils import set_deterministic_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the RGB-infrared aerial detector")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--fold", type=int, default=None, help="VEDAI fold index (1-10)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-dir", type=str, default="runs/train")
    p.add_argument("--opts", nargs="*", default=[], help="Config overrides, e.g. faca.num_dct_bases=5")
    p.add_argument("--synthetic", action="store_true", help="Smoke test on synthetic RGB-IR data")
    return p.parse_args()


def read_ids(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [Path(line.strip()).stem for line in f if line.strip()]


def build_datasets(cfg: SFMConfig, ds_cfg: Dict, fold: Optional[int], seed: int) -> Tuple[Dataset, Dataset]:
    t_train = PairedAerialTransform(
        width=cfg.train.input_width, height=cfg.train.input_height, hflip_prob=cfg.train.hflip_prob,
        scale_jitter=cfg.train.scale_jitter, rgb_photometric_jitter=cfg.train.rgb_photometric_jitter, is_train=True,
    )
    t_val = PairedAerialTransform(width=cfg.train.input_width, height=cfg.train.input_height, is_train=False)
    root = Path(ds_cfg["root"])

    if "num_folds" in ds_cfg:  # VEDAI: predefined folds over a flat image directory
        if fold is None:
            raise SystemExit("This dataset uses predefined folds; pass --fold 1..%d" % ds_cfg["num_folds"])
        train_ids = read_ids(root / ds_cfg["fold_train_list"].format(fold=fold))
        fit_ids, val_ids = build_holdout_val_split(train_ids, val_ratio=ds_cfg.get("inner_val_ratio", 0.1), seed=seed)
        return (PairedRGBIRDataset(root, split="", transform=t_train, ids=fit_ids),
                PairedRGBIRDataset(root, split="", transform=t_val, ids=val_ids))

    return (PairedRGBIRDataset(root, split=ds_cfg["splits"]["train"], transform=t_train),
            PairedRGBIRDataset(root, split=ds_cfg["splits"]["val"], transform=t_val))


def main() -> None:
    args = parse_args()
    cfg = SFMConfig.from_yaml(args.config)
    with open(args.dataset, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)

    cfg.decoder.num_classes = int(ds_cfg["num_classes"])
    cfg.apply_overrides(args.opts)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    set_deterministic_seed(args.seed)
    model = build_detector(cfg)

    if args.synthetic:
        train_ds = SyntheticRGBIRDataset(num_samples=8, height=128, width=160, num_classes=cfg.decoder.num_classes)
        val_ds = SyntheticRGBIRDataset(num_samples=4, height=128, width=160, num_classes=cfg.decoder.num_classes)
        workers = 0
    else:
        train_ds, val_ds = build_datasets(cfg, ds_cfg, args.fold, args.seed)
        workers = args.workers

    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                              num_workers=workers, collate_fn=paired_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=workers, collate_fn=paired_collate_fn)

    tag = f"{cfg.name}_seed{args.seed}" + (f"_fold{args.fold:02d}" if args.fold else "")
    save_dir = Path(args.save_dir) / tag
    trainer = SFMTrainer(model, cfg, save_dir=save_dir)
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    best_ap = -1.0
    history = []
    for epoch in range(1, cfg.train.epochs + 1):
        losses = trainer.train_one_epoch(train_loader, epoch=epoch)
        evaluator = DetectionEvaluator(num_classes=cfg.decoder.num_classes)
        model.eval()
        with torch.inference_mode():
            for rgb, ir, targets in val_loader:
                out = model(rgb.to(trainer.device), ir.to(trainer.device), v_ir=1)
                evaluator.update(out["pred_logits"], out["pred_boxes"], targets)
        metrics = evaluator.summarize()
        history.append({"epoch": epoch, **losses, **metrics})
        if metrics[cfg.train.val_metric] > best_ap:
            best_ap = metrics[cfg.train.val_metric]
            trainer.save_checkpoint(save_dir / "best.pt", epoch, best_ap)
        print(f"[{tag}] epoch {epoch:02d}/{cfg.train.epochs} loss={losses['loss_total']:.4f} "
              f"val {cfg.train.val_metric}={metrics[cfg.train.val_metric]:.2f} AP50={metrics['AP50']:.2f}")

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
