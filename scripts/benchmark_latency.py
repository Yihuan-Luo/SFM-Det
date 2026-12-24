"""FP16 CUDA-synchronized latency benchmark CLI (CUDA Graph vs. eager mode)."""

from __future__ import annotations

import argparse
import json
import torch

from sfm_det.config import SFMConfig
from sfm_det.engine import LatencyProfiler
from sfm_det.models import build_detector


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark FP16 single-image forward latency")
    p.add_argument("--config", type=str, default="configs/models/sfm_full.yaml")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()

    cfg = SFMConfig.from_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg).to(device).eval()

    profiler = LatencyProfiler(
        model,
        height=cfg.train.input_height,
        width=cfg.train.input_width,
        warmup_iters=args.warmup,
        timed_iters=args.iters,
        num_runs=args.runs,
        use_fp16=True,
    )
    stats = profiler.benchmark(capture_decoder_graph=(not args.no_graph))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
