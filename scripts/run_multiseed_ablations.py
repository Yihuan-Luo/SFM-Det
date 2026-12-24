"""Automated 3-seed runner for stepwise, modular, leave-one-out, and loss ablations."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ABLATION_CONFIGS = [
    "configs/models/paired_rtdetr_concat.yaml",
    "configs/models/ablations/msm_only.yaml",
    "configs/models/ablations/faca_only.yaml",
    "configs/models/ablations/ccff_only.yaml",
    "configs/models/ablations/msm_faca.yaml",
    "configs/models/ablations/msm_ccff.yaml",
    "configs/models/ablations/faca_ccff.yaml",
    "configs/models/ablations/ccff_removed.yaml",
    "configs/models/ablations/faca_se.yaml",
    "configs/models/ablations/faca_eca.yaml",
    "configs/models/sfm_full.yaml",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-seed ablation suite (seeds 42, 123, 3407)")
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 3407])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    for cfg_path in ABLATION_CONFIGS:
        for seed in args.seeds:
            cmd = [
                sys.executable,
                "scripts/train.py",
                "--config", cfg_path,
                "--dataset", args.dataset,
                "--seed", str(seed),
            ]
            print("Running:", " ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
