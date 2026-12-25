"""Evaluate trained checkpoints on the ten predefined VEDAI-512 folds.

Reports per-fold AP50, the unweighted fold mean, and (when a second model is
given) a paired t-test across folds.

  python scripts/eval_vedai_folds.py \
      --config configs/models/sfm_full.yaml --ckpt-pattern runs/train/sfm_full_seed42_fold{fold:02d}/best.pt \
      --baseline-config configs/models/paired_rtdetr_concat.yaml \
      --baseline-pattern runs/train/paired_rtdetr_concat_seed42_fold{fold:02d}/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import torch
import yaml
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.data import PairedAerialTransform, PairedRGBIRDataset, paired_collate_fn
from sfm_det.engine import DetectionEvaluator, paired_fold_ttest
from sfm_det.models import build_detector


def read_ids(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [Path(line.strip()).stem for line in f if line.strip()]


def fold_scores(cfg_path: str, pattern: str, ds_cfg: dict, device: torch.device) -> List[float]:
    cfg = SFMConfig.from_yaml(cfg_path)
    cfg.decoder.num_classes = int(ds_cfg["num_classes"])
    root = Path(ds_cfg["root"])
    tf = PairedAerialTransform(width=cfg.train.input_width, height=cfg.train.input_height, is_train=False)
    scores = []
    for fold in range(1, int(ds_cfg["num_folds"]) + 1):
        model = build_detector(cfg).to(device).eval()
        ckpt = torch.load(pattern.format(fold=fold), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_ids = read_ids(root / ds_cfg["fold_test_list"].format(fold=fold))
        loader = DataLoader(PairedRGBIRDataset(root, split="", transform=tf, ids=test_ids),
                            batch_size=8, shuffle=False, collate_fn=paired_collate_fn)
        ev = DetectionEvaluator(num_classes=cfg.decoder.num_classes)
        with torch.inference_mode():
            for rgb, ir, targets in loader:
                out = model(rgb.to(device), ir.to(device), v_ir=1)
                ev.update(out["pred_logits"], out["pred_boxes"], targets)
        scores.append(ev.summarize()["AP50"])
        print(f"{cfg.name} fold {fold:02d}: AP50={scores[-1]:.2f}")
    return scores


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="configs/datasets/vedai512.yaml")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt-pattern", required=True)
    p.add_argument("--baseline-config", default=None)
    p.add_argument("--baseline-pattern", default=None)
    p.add_argument("--out", default="runs/vedai_folds.json")
    args = p.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    result = {"proposed": fold_scores(args.config, args.ckpt_pattern, ds_cfg, device)}
    result["proposed_mean"] = sum(result["proposed"]) / len(result["proposed"])
    if args.baseline_config and args.baseline_pattern:
        result["baseline"] = fold_scores(args.baseline_config, args.baseline_pattern, ds_cfg, device)
        result["paired_test"] = paired_fold_ttest(result["baseline"], result["proposed"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "proposed" and k != "baseline"}, indent=2))


if __name__ == "__main__":
    main()
