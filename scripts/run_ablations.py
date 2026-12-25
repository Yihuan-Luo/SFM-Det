"""Run the ablation configurations that correspond to the stepwise and factorial tables.

Each configuration can be repeated over several seeds:
  python scripts/run_ablations.py --dataset configs/datasets/dronevehicle.yaml --seeds 42 123 3407
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

STEPWISE = [
    "configs/models/paired_rtdetr_concat.yaml",
    "configs/models/ablations/stepwise_1_context.yaml",
    "configs/models/ablations/stepwise_2_context_selection.yaml",
    "configs/models/ablations/stepwise_3_full_encoder.yaml",
    "configs/models/ablations/stepwise_4_separable_decoder.yaml",
    "configs/models/sfm_full.yaml",
]
FACTORIAL = sorted(str(p).replace("\\", "/") for p in Path("configs/models/ablations").glob("factorial_*.yaml"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=str, default="configs/datasets/dronevehicle.yaml")
    p.add_argument("--group", choices=["stepwise", "factorial", "all"], default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    configs = {"stepwise": STEPWISE, "factorial": FACTORIAL, "all": STEPWISE + FACTORIAL}[args.group]
    for cfg_path in configs:
        for seed in args.seeds:
            cmd = [sys.executable, "scripts/train.py", "--config", cfg_path, "--dataset", args.dataset,
                   "--seed", str(seed)]
            print("Running:", " ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

