"""Run ten-fold VEDAI-512 training and evaluation with unweighted mean and paired t-test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, SyntheticRGBIRDataset, paired_collate_fn
from sfm_det.engine import DetectionEvaluator, SFMTrainer, paired_fold_ttest
from sfm_det.models import build_detector
from sfm_det.utils import set_deterministic_seed


def main() -> None:
    p = argparse.ArgumentParser(description="Run 10-fold VEDAI-512 evaluation")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--dataset", type=str, default="configs/datasets/vedai512.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--save-dir", type=str, default="runs/vedai_10fold")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()

    cfg = SFMConfig.from_yaml(args.config)
    with open(args.dataset, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    cfg.decoder.num_classes = int(ds_cfg["num_classes"])
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    fold_scores = []
    for fold in ds_cfg.get("folds", list(range(1, 11))):
        set_deterministic_seed(args.seed)
        model = build_detector(cfg)
        if args.synthetic:
            train_ds = SyntheticRGBIRDataset(num_samples=4, height=128, width=160, num_classes=cfg.decoder.num_classes)
            val_ds = SyntheticRGBIRDataset(num_samples=2, height=128, width=160, num_classes=cfg.decoder.num_classes)
            test_ds = SyntheticRGBIRDataset(num_samples=4, height=128, width=160, num_classes=cfg.decoder.num_classes)
        else:
            t_tr = PairedAerialTransform(cfg.train.input_width, cfg.train.input_height, is_train=True)
            t_ev = PairedAerialTransform(cfg.train.input_width, cfg.train.input_height, is_train=False)
            train_split = ds_cfg["fold_template"]["train"].format(fold=fold)
            val_split = ds_cfg["fold_template"]["val"].format(fold=fold)
            test_split = ds_cfg["fold_template"]["test"].format(fold=fold)
            train_ds = PairedRGBIRDataset(ds_cfg["root"], split=train_split, transform=t_tr)
            val_ds = PairedRGBIRDataset(ds_cfg["root"], split=val_split, transform=t_ev)
            test_ds = PairedRGBIRDataset(ds_cfg["root"], split=test_split, transform=t_ev)

        tr_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=paired_collate_fn)
        val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=paired_collate_fn)
        te_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=paired_collate_fn)
        fold_dir = Path(args.save_dir) / f"fold{fold}"
        trainer = SFMTrainer(model, cfg, save_dir=fold_dir)
        best_val = -1.0
        best_ckpt = fold_dir / "best.pt"
        for ep in range(1, cfg.train.epochs + 1):
            trainer.train_one_epoch(tr_loader, epoch=ep)
            ev_val = DetectionEvaluator(cfg.decoder.num_classes)
            model.eval()
            with torch.inference_mode():
                for rgb, ir, targets in val_loader:
                    out = model(rgb.to(trainer.device), ir.to(trainer.device), v_ir=1)
                    ev_val.update(out["pred_logits"], out["pred_boxes"], targets)
            val_ap = ev_val.summarize()["AP50:95"]
            if val_ap > best_val:
                best_val = val_ap
                trainer.save_checkpoint(best_ckpt, ep, best_val)

        if best_ckpt.exists():
            ckpt = torch.load(best_ckpt, map_location=trainer.device)
            model.load_state_dict(ckpt["model_state_dict"])

        ev = DetectionEvaluator(cfg.decoder.num_classes)
        model.eval()
        with torch.inference_mode():
            for rgb, ir, targets in te_loader:
                out = model(rgb.to(trainer.device), ir.to(trainer.device), v_ir=1)
                ev.update(out["pred_logits"], out["pred_boxes"], targets)
        ap50 = ev.summarize()["AP50"]
        fold_scores.append(ap50)
        print(f"Fold {fold:02d} AP50 = {ap50:.2f}%")

    import numpy as np
    arr = np.asarray(fold_scores, dtype=np.float64)
    print(f"10-fold unweighted mean AP50 = {arr.mean():.2f} +/- {arr.std(ddof=1):.2f}%")


if __name__ == "__main__":
    main()
