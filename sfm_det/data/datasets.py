"""Paired RGB-infrared aerial dataset loader and synthetic unit-test dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from sfm_det.data.transforms import PairedAerialTransform


class PairedRGBIRDataset(Dataset):
    """Generic YOLO-format paired RGB + infrared aerial detection dataset.

    Expected directory layout (``split`` may be empty for flat layouts such as VEDAI):
      root/
        images_rgb/<split>/*.jpg|png
        images_ir/<split>/*.jpg|png
        labels/<split>/*.txt   (class cx cy w h in [0, 1])

    ``ids`` optionally restricts the dataset to a list of image stems, which is
    how the predefined VEDAI folds are selected.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform: Optional[PairedAerialTransform] = None,
        illumination_map: Optional[Dict[str, str]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.rgb_dir = self.root / "images_rgb" / split
        self.ir_dir = self.root / "images_ir" / split
        self.lbl_dir = self.root / "labels" / split
        self.transform = transform
        self.illumination_map = illumination_map or {}

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif"}
        self.rgb_files = sorted(
            [p for p in self.rgb_dir.iterdir() if p.suffix.lower() in exts]
        ) if self.rgb_dir.exists() else []
        if ids is not None:
            keep = set(ids)
            self.rgb_files = [p for p in self.rgb_files if p.stem in keep]

    def __len__(self) -> int:
        return len(self.rgb_files)

    def _find_ir(self, stem: str) -> Path:
        for ext in (".jpg", ".png", ".jpeg", ".tif", ".bmp"):
            cand = self.ir_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Missing paired IR image for stem '{stem}' in {self.ir_dir}")

    def _load_labels(self, stem: str) -> Tuple[torch.Tensor, torch.Tensor]:
        lbl_path = self.lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
        boxes, labels = [], []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    labels.append(int(float(parts[0])))
                    boxes.append([float(x) for x in parts[1:5]])
        if not boxes:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)

    def __getitem__(self, idx: int):
        rgb_path = self.rgb_files[idx]
        ir_path = self._find_ir(rgb_path.stem)

        rgb_arr = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        ir_arr = np.asarray(Image.open(ir_path).convert("L"), dtype=np.float32) / 255.0

        img_rgb = torch.from_numpy(rgb_arr).permute(2, 0, 1)  # (3, H, W)
        img_ir = torch.from_numpy(ir_arr).unsqueeze(0)        # (1, H, W)
        boxes, labels = self._load_labels(rgb_path.stem)

        mean_lum = float(img_rgb.mean().item())
        illum = self.illumination_map.get(rgb_path.stem, "night" if mean_lum < 0.25 else "day")
        target = {"boxes": boxes, "labels": labels, "image_id": rgb_path.stem, "illumination": illum}

        if self.transform is not None:
            img_rgb, img_ir, target = self.transform(img_rgb, img_ir, target)
        return img_rgb, img_ir, target


class SyntheticRGBIRDataset(Dataset):
    """Lightweight synthetic RGB-IR dataset for CI, smoke tests, and latency benchmarking."""

    def __init__(
        self,
        num_samples: int = 8,
        height: int = 128,
        width: int = 160,
        num_classes: int = 5,
    ) -> None:
        self.num_samples = num_samples
        self.height = height
        self.width = width
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        g = torch.Generator().manual_seed(1000 + idx)
        img_rgb = torch.rand((3, self.height, self.width), generator=g)
        img_ir = torch.rand((1, self.height, self.width), generator=g)
        num_obj = 2 + (idx % 3)
        cx = torch.rand((num_obj,), generator=g) * 0.7 + 0.15
        cy = torch.rand((num_obj,), generator=g) * 0.7 + 0.15
        bw = torch.rand((num_obj,), generator=g) * 0.12 + 0.04
        bh = torch.rand((num_obj,), generator=g) * 0.12 + 0.04
        boxes = torch.stack([cx, cy, bw, bh], dim=-1)
        labels = torch.randint(0, self.num_classes, (num_obj,), generator=g)
        illum = "night" if idx % 2 == 1 else "day"
        return img_rgb, img_ir, {"boxes": boxes, "labels": labels, "image_id": f"syn_{idx}", "illumination": illum}


def paired_collate_fn(batch):
    rgbs = torch.stack([b[0] for b in batch], dim=0)
    irs = torch.stack([b[1] for b in batch], dim=0)
    targets = [b[2] for b in batch]
    return rgbs, irs, targets
