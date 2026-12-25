"""AdamW + Cosine Warm-Up Trainer with held-out AP50:95 checkpointing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional
import torch
from torch.utils.data import DataLoader

from sfm_det.config import SFMConfig
from sfm_det.losses import SFMCriterion
from sfm_det.models import SFMDetector


class SFMTrainer:
    """Standardized training loop shared identically across the full model and all baselines."""

    def __init__(
        self,
        model: SFMDetector,
        cfg: SFMConfig,
        device: Optional[torch.device] = None,
        save_dir: str | Path = "runs/sfm",
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.criterion = SFMCriterion(cfg).to(self.device)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        backbone_params = [p for n, p in self.model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        other_params = [p for n, p in self.model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": cfg.train.lr_backbone},
                {"params": other_params, "lr": cfg.train.lr_fusion_decoder},
            ],
            weight_decay=cfg.train.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.amp_fp16 and self.device.type == "cuda"))

    def _lr_multiplier(self, epoch: int) -> float:
        warmup = self.cfg.train.warmup_epochs
        total = self.cfg.train.epochs
        min_ratio = self.cfg.train.min_lr / max(self.cfg.train.lr_fusion_decoder, 1e-12)
        if epoch <= warmup:
            return float(epoch) / float(max(warmup, 1))
        progress = float(epoch - warmup) / float(max(total - warmup, 1))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    def _update_lr(self, epoch: int) -> None:
        mult = self._lr_multiplier(epoch)
        self.optimizer.param_groups[0]["lr"] = self.cfg.train.lr_backbone * mult
        self.optimizer.param_groups[1]["lr"] = self.cfg.train.lr_fusion_decoder * mult

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        self._update_lr(epoch)
        totals: Dict[str, float] = {}
        n_steps = 0

        for img_rgb, img_ir, targets in loader:
            img_rgb = img_rgb.to(self.device, non_blocking=True)
            img_ir = img_ir.to(self.device, non_blocking=True)
            gpu_targets = [
                {"boxes": t["boxes"].to(self.device), "labels": t["labels"].to(self.device)}
                for t in targets
            ]

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(self.cfg.train.amp_fp16 and self.device.type == "cuda")):
                outputs = self.model(img_rgb, img_ir, v_ir=1)
                loss_dict = self.criterion(outputs, gpu_targets, epoch=epoch)
                loss = loss_dict["loss_total"]

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.train.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for k, v in loss_dict.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach().item())
            n_steps += 1

        return {k: v / max(n_steps, 1) for k, v in totals.items()}

    def save_checkpoint(self, path: Path, epoch: int, val_ap: float) -> None:
        torch.save(
            {
                "epoch": epoch,
                "val_ap50_95": val_ap,
                "model_state_dict": self.model.state_dict(),
                "config": self.cfg.to_dict(),
            },
            path,
        )
