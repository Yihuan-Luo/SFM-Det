"""Dataset preparation utility for DroneVehicle border cropping, OBB->AABB, and 10% val splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sfm_det.data.converters import build_holdout_val_split


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare held-out 10% validation splits for RGB-IR aerial datasets")
    p.add_argument("--images-dir", type=str, required=True, help="Directory of training RGB images")
    p.add_argument("--out-json", type=str, required=True, help="Output JSON storing train/val sample IDs")
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    img_dir = Path(args.images_dir)
    stems = sorted([f.stem for f in img_dir.iterdir() if f.suffix.lower() in {".jpg", ".png", ".jpeg", ".tif"}])
    train_ids, val_ids = build_holdout_val_split(stems, val_ratio=args.val_ratio, seed=args.seed)
    out = {"seed": args.seed, "val_ratio": args.val_ratio, "train": train_ids, "val": val_ids}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Split {len(stems)} samples -> {len(train_ids)} train / {len(val_ids)} val saved to {args.out_json}")


if __name__ == "__main__":
    main()
