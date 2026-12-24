"""FP16 CUDA-synchronized forward latency profiler with CUDA Graph capture and per-op decoder timing."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple
import numpy as np
import torch

from sfm_det.models import SFMDetector


class LatencyProfiler:
    """Measures batch-size-1 FP16 forward latency after warm-up across multiple runs.

    Protocol:
      - 100 warm-up iterations, 1,000 timed iterations (configurable for quick smoke runs).
      - Explicit torch.cuda.synchronize() + torch.cuda.Event timing.
      - Repeated across 5 independent runs (median ± std and P90).
      - Supports both eager PyTorch and PyTorch CUDA Graph capture for the decoder stage.
    """

    def __init__(
        self,
        model: SFMDetector,
        height: int = 512,
        width: int = 640,
        warmup_iters: int = 100,
        timed_iters: int = 1000,
        num_runs: int = 5,
        use_fp16: bool = True,
    ) -> None:
        self.model = model.eval()
        self.height = height
        self.width = width
        self.warmup_iters = warmup_iters
        self.timed_iters = timed_iters
        self.num_runs = num_runs
        self.use_fp16 = use_fp16
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def _time_callable(self, fn) -> Tuple[float, float]:
        use_cuda = self.device.type == "cuda"
        for _ in range(self.warmup_iters):
            fn()
        if use_cuda:
            torch.cuda.synchronize()

        times_ms: List[float] = []
        for _ in range(self.timed_iters):
            if use_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize()
                times_ms.append(float(start.elapsed_time(end)))
            else:
                t0 = time.perf_counter()
                fn()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        return float(np.median(arr)), float(np.percentile(arr, 90))

    @torch.inference_mode()
    def benchmark(self, capture_decoder_graph: bool = True) -> Dict[str, float]:
        rgb = torch.randn((1, 3, self.height, self.width), device=self.device)
        ir = torch.randn((1, 1, self.height, self.width), device=self.device)
        amp_enabled = self.use_fp16 and self.device.type == "cuda"

        # Precompute pyramid once to isolate decoder timing
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            g_pyr, _ = self.model.encode(rgb, ir, v_ir=1)

        def run_full():
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                self.model(rgb, ir, v_ir=1)

        def run_decoder_eager():
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                self.model.decoder(g_pyr)

        full_medians, full_p90s = [], []
        dec_eager_medians = []
        for _ in range(self.num_runs):
            m, p90 = self._time_callable(run_full)
            full_medians.append(m)
            full_p90s.append(p90)
            dm, _ = self._time_callable(run_decoder_eager)
            dec_eager_medians.append(dm)

        result = {
            "full_median_ms": float(np.mean(full_medians)),
            "full_median_std_ms": float(np.std(full_medians, ddof=1)) if self.num_runs > 1 else 0.0,
            "full_p90_ms": float(np.mean(full_p90s)),
            "decoder_eager_ms": float(np.mean(dec_eager_medians)),
            "decoder_eager_std_ms": float(np.std(dec_eager_medians, ddof=1)) if self.num_runs > 1 else 0.0,
        }

        # Optional CUDA Graph capture for the decoder stage
        if capture_decoder_graph and self.device.type == "cuda":
            static_pyr = {k: v.clone() for k, v in g_pyr.items()}
            # Warmup stream before graph capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        _ = self.model.decoder(static_pyr)
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    _ = self.model.decoder(static_pyr)

            dec_graph_medians = []
            for _ in range(self.num_runs):
                gm, _ = self._time_callable(g.replay)
                dec_graph_medians.append(gm)
            result["decoder_graph_ms"] = float(np.mean(dec_graph_medians))
            result["decoder_graph_std_ms"] = float(np.std(dec_graph_medians, ddof=1)) if self.num_runs > 1 else 0.0

        return result
