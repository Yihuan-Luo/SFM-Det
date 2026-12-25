"""FP16 CUDA-synchronized forward latency profiler with full-model CUDA Graph capture and per-op decoder timing."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple
import numpy as np
import torch

from sfm_det.models import SFMDetector
from sfm_det.modules.sep_dynamic_decoder import SepDynamicDecoder, _inverse_sigmoid, _sample_local_windows


class LatencyProfiler:
    """Measures batch-size-1 FP16 whole-model forward latency after warm-up across multiple runs.

    Protocol:
      - 100 warm-up iterations, 1,000 timed iterations (configurable for quick smoke runs).
      - Explicit torch.cuda.synchronize() + torch.cuda.Event timing.
      - Repeated across 5 independent runs (median ± std and P90).
      - Reports both eager PyTorch and CUDA-graph-captured whole-model + decoder timings,
        plus a five-stage per-operation breakdown for the separable dynamic decoder.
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
    def profile_decoder_ops(self, g_pyr: Dict[int, torch.Tensor]) -> Dict[str, float]:
        """Measure per-operation breakdown across all six separable decoder layers."""
        if not isinstance(self.model.decoder, SepDynamicDecoder):
            return {}
        dec = self.model.decoder
        amp_enabled = self.use_fp16 and self.device.type == "cuda"
        pyramid = [g_pyr[3], g_pyr[4], g_pyr[5]]
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            q0, b0 = dec.select_queries(g_pyr)

        totals = {"window_gather_ms": 0.0, "kernel_gen_ms": 0.0, "sep_filter_ms": 0.0, "query_mhsa_ms": 0.0, "ffn_heads_ms": 0.0}
        layer = dec.layers[0]
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            wins = [_sample_local_windows(f, b0, layer.window_size) for f in pyramid]
            kd = torch.softmax(layer.dw_kernel_gen(q0), dim=-1).unsqueeze(2)
            kp = layer.pw_kernel_gen(q0)
            alpha = torch.softmax(layer.scale_weights(q0), dim=-1)

        def op_gather():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                for f in pyramid:
                    _ = _sample_local_windows(f, b0, layer.window_size)

        def op_kgen():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                _ = torch.softmax(layer.dw_kernel_gen(q0), dim=-1)
                _ = layer.pw_kernel_gen(q0)
                _ = torch.softmax(layer.scale_weights(q0), dim=-1)

        def op_filter():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                ctx = torch.zeros_like(q0)
                for idx, w in enumerate(wins):
                    dw_out = (w.flatten(3) * kd).sum(dim=-1)
                    ctx = ctx + alpha[:, :, idx : idx + 1] * (dw_out * kp)

        def op_mhsa():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                _ = layer.self_attn(q0, q0, q0, need_weights=False)

        def op_ffn():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                h = layer.norm1(q0)
                qn = layer.norm2(h + layer.ffn(h))
                _ = torch.sigmoid(_inverse_sigmoid(b0) + layer.box_delta(qn))
                _ = dec.cls_heads[0](qn)
                _ = dec.box_heads[0](qn)

        n_layers = float(len(dec.layers))
        totals["window_gather_ms"] = self._time_callable(op_gather)[0] * n_layers
        totals["kernel_gen_ms"] = self._time_callable(op_kgen)[0] * n_layers
        totals["sep_filter_ms"] = self._time_callable(op_filter)[0] * n_layers
        totals["query_mhsa_ms"] = self._time_callable(op_mhsa)[0] * n_layers
        totals["ffn_heads_ms"] = self._time_callable(op_ffn)[0] * n_layers
        return totals

    @torch.inference_mode()
    def benchmark(self, capture_decoder_graph: bool = True, profile_ops: bool = False) -> Dict[str, float]:
        rgb = torch.randn((1, 3, self.height, self.width), device=self.device)
        ir = torch.randn((1, 1, self.height, self.width), device=self.device)
        amp_enabled = self.use_fp16 and self.device.type == "cuda"

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            g_pyr, _ = self.model.encode(rgb, ir, v_ir=1)

        def run_full_eager():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                self.model(rgb, ir, v_ir=1)

        def run_decoder_eager():
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                self.model.decoder(g_pyr)

        full_eager_medians, full_eager_p90s = [], []
        dec_eager_medians = []
        for _ in range(self.num_runs):
            m, p90 = self._time_callable(run_full_eager)
            full_eager_medians.append(m)
            full_eager_p90s.append(p90)
            dm, _ = self._time_callable(run_decoder_eager)
            dec_eager_medians.append(dm)

        result = {
            "full_eager_ms": float(np.mean(full_eager_medians)),
            "full_eager_std_ms": float(np.std(full_eager_medians, ddof=1)) if self.num_runs > 1 else 0.0,
            "full_eager_p90_ms": float(np.mean(full_eager_p90s)),
            "full_median_ms": float(np.mean(full_eager_medians)),
            "full_median_std_ms": float(np.std(full_eager_medians, ddof=1)) if self.num_runs > 1 else 0.0,
            "full_p90_ms": float(np.mean(full_eager_p90s)),
            "decoder_eager_ms": float(np.mean(dec_eager_medians)),
            "decoder_eager_std_ms": float(np.std(dec_eager_medians, ddof=1)) if self.num_runs > 1 else 0.0,
        }

        # CUDA Graph capture for the decoder stage + full-model forward with captured decoder
        if capture_decoder_graph and self.device.type == "cuda":
            static_pyr = {k: v.clone() for k, v in g_pyr.items()}
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    with torch.cuda.amp.autocast(enabled=amp_enabled):
                        _ = self.model.decoder(static_pyr)
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    _ = self.model.decoder(static_pyr)

            def run_full_graph():
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    pyr_now, _ = self.model.encode(rgb, ir, v_ir=1)
                for lvl, tensor in pyr_now.items():
                    static_pyr[lvl].copy_(tensor)
                g.replay()

            dec_graph_medians, full_graph_medians, full_graph_p90s = [], [], []
            for _ in range(self.num_runs):
                gm, _ = self._time_callable(g.replay)
                dec_graph_medians.append(gm)
                fm, fp90 = self._time_callable(run_full_graph)
                full_graph_medians.append(fm)
                full_graph_p90s.append(fp90)
            result["decoder_graph_ms"] = float(np.mean(dec_graph_medians))
            result["decoder_graph_std_ms"] = float(np.std(dec_graph_medians, ddof=1)) if self.num_runs > 1 else 0.0
            result["full_graph_ms"] = float(np.mean(full_graph_medians))
            result["full_graph_std_ms"] = float(np.std(full_graph_medians, ddof=1)) if self.num_runs > 1 else 0.0
            result["full_graph_p90_ms"] = float(np.mean(full_graph_p90s))
            result["full_median_ms"] = result["full_graph_ms"]
            result["full_median_std_ms"] = result["full_graph_std_ms"]
            result["full_p90_ms"] = result["full_graph_p90_ms"]

        if profile_ops:
            result.update(self.profile_decoder_ops(g_pyr))

        return result
