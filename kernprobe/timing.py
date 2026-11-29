"""Anti-noise microbenchmark timing engine: L2 flush, A-B-A-B, Graph split, NVML & Vulkan timestamps."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch

from kernprobe.schema import loads_strict_json
from kernprobe.telemetry import ClockTempSample, NvmlSampler, get_device_l2_bytes


class L2CacheFlusher:
    """Allocates a device buffer strictly larger than GPU L2 cache and flushes before runs."""

    def __init__(self, device_index: int = 0, multiplier: float = 2.0, min_bytes: int = 64 * 1024 * 1024) -> None:
        self.device_index = device_index
        self.device_l2_bytes = get_device_l2_bytes(device_index)
        target_bytes = max(int(self.device_l2_bytes * multiplier) if self.device_l2_bytes > 0 else 0, min_bytes)
        # Ensure strictly larger than L2 when L2 size is known
        if self.device_l2_bytes > 0 and target_bytes <= self.device_l2_bytes:
            target_bytes = self.device_l2_bytes + (16 * 1024 * 1024)
        self.buffer_bytes = target_bytes
        if torch.cuda.is_available():
            self._buf = torch.empty((self.buffer_bytes,), dtype=torch.uint8, device=f"cuda:{device_index}")
        else:
            self._buf = torch.empty((1,), dtype=torch.uint8, device="cpu")

    def flush(self) -> None:
        if self._buf.is_cuda:
            self._buf.zero_()


def bootstrap_median_ci(
    samples: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute percentile bootstrap confidence interval for the median."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty samples")
    if arr.size == 1:
        val = float(arr[0])
        return {"level": confidence, "low": round(val, 6), "high": round(val, 6), "resamples": resamples}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    medians = np.median(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(medians, alpha))
    high = float(np.quantile(medians, 1.0 - alpha))
    return {
        "level": confidence,
        "low": round(low, 6),
        "high": round(high, 6),
        "resamples": resamples,
    }


def compute_timing_stats(
    samples_us: Sequence[float],
    clock_temp_samples: Sequence[ClockTempSample | dict[str, Any]] | None = None,
    unit: str = "us",
    bootstrap_resamples: int = 2000,
    graph_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute canonical timing statistics matching bench_report.v1.json."""
    arr = np.asarray(samples_us, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_us must not be empty")

    if unit == "ms":
        arr = arr / 1000.0
    elif unit == "ns":
        arr = arr * 1000.0
    elif unit != "us":
        raise ValueError(f"Unsupported timing unit: {unit!r}")

    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    p95 = float(np.percentile(arr, 95.0))
    p99 = float(np.percentile(arr, 99.0))
    iqr = float(max(0.0, q75 - q25))

    serialized_samples: list[dict[str, Any]] = []
    if clock_temp_samples:
        for s in clock_temp_samples:
            serialized_samples.append(s.to_dict() if hasattr(s, "to_dict") else dict(s))

    stats: dict[str, Any] = {
        "unit": unit,
        "samples_count": int(arr.size),
        "median": round(float(median), 6),
        "iqr": round(iqr, 6),
        "p95": round(p95, 6),
        "p99": round(p99, 6),
        "mean": round(float(np.mean(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "bootstrap_ci": bootstrap_median_ci(arr, resamples=bootstrap_resamples),
        "clock_temp_samples": serialized_samples,
    }
    if graph_split is not None:
        stats["graph_split"] = graph_split
    return stats


def measure_cuda_graph_split(
    fn: Callable[[], Any],
    warmup: int = 5,
    graph_batch: int = 20,
    repeats: int = 15,
) -> dict[str, Any] | None:
    """Measure pure GPU kernel time via batched CUDA Graph vs eager host+kernel latency."""
    if not torch.cuda.is_available():
        return None

    # Eager wall-clock (dispatch + kernel + sync) per invocation
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    eager_samples_us: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        eager_samples_us.append((time.perf_counter() - t0) * 1e6)
    eager_med_us = float(np.median(eager_samples_us))

    # Capture single-kernel graph and batched-K-kernel graph to subtract graph replay overhead
    s = torch.cuda.Stream()
    try:
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=s):
            fn()

        gN = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gN, stream=s):
            for _ in range(graph_batch):
                fn()
        torch.cuda.synchronize()
    except Exception:
        return None

    def _time_graph(graph: torch.cuda.CUDAGraph) -> float:
        times_ms: list[float] = []
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        # Warmup replay
        graph.replay()
        torch.cuda.synchronize()
        for _ in range(repeats):
            ev_start.record()
            graph.replay()
            ev_end.record()
            ev_end.synchronize()
            times_ms.append(ev_start.elapsed_time(ev_end))
        return float(np.median(times_ms)) * 1000.0

    t1_us = _time_graph(g1)
    tN_us = _time_graph(gN)
    # Differential pure kernel time eliminates fixed graph launch overhead
    pure_kernel_us = max(0.0, (tN_us - t1_us) / max(1, graph_batch - 1))
    # If pure kernel is tiny/noisy, bound cleanly by t1_us
    if pure_kernel_us == 0.0 and t1_us > 0.0:
        pure_kernel_us = tN_us / graph_batch

    host_overhead_us = max(0.0, eager_med_us - pure_kernel_us)
    speedup = eager_med_us / max(t1_us, 1e-6)
    return {
        "host_launch_overhead_us": round(host_overhead_us, 4),
        "pure_kernel_us": round(pure_kernel_us, 4),
        "end_to_end_us": round(eager_med_us, 4),
        "speedup_factor": round(speedup, 4),
    }


@dataclass
class BenchConfig:
    warmup_iters: int = 10
    measured_iters: int = 50
    l2_flush: bool = True
    device_index: int = 0
    measure_graph_split: bool = True
    nvml_sample_every: int = 10
    use_cuda: bool | None = None

    def validate(self) -> None:
        if self.measured_iters < 1:
            raise ValueError("measured_iters must be at least 1")
        if self.warmup_iters < 0:
            raise ValueError("warmup_iters must be nonnegative")


def benchmark_single(
    fn: Callable[[], Any],
    config: BenchConfig | None = None,
    flusher: L2CacheFlusher | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run an anti-noise microbenchmark on a single callable.

    Returns (timing_stats_dict, methodology_metadata).
    """
    cfg = config or BenchConfig()
    cfg.validate()
    use_cuda = torch.cuda.is_available() if cfg.use_cuda is None else cfg.use_cuda
    active_flusher = (flusher or L2CacheFlusher(cfg.device_index)) if cfg.l2_flush and use_cuda else None
    nvml = NvmlSampler(cfg.device_index if use_cuda else None)
    t0_perf = time.perf_counter()
    samples_telemetry: list[ClockTempSample] = [nvml.sample(t0_perf)]

    try:
        for _ in range(cfg.warmup_iters):
            if cfg.l2_flush and active_flusher is not None:
                active_flusher.flush()
            fn()
        if use_cuda:
            torch.cuda.synchronize()

        samples_us: list[float] = []
        if use_cuda:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            for i in range(cfg.measured_iters):
                if cfg.l2_flush and active_flusher is not None:
                    active_flusher.flush()
                ev_start.record()
                fn()
                ev_end.record()
                ev_end.synchronize()
                samples_us.append(ev_start.elapsed_time(ev_end) * 1000.0)
                if cfg.nvml_sample_every > 0 and (i + 1) % cfg.nvml_sample_every == 0:
                    samples_telemetry.append(nvml.sample(t0_perf))
        else:
            for i in range(cfg.measured_iters):
                t_a = time.perf_counter()
                fn()
                samples_us.append((time.perf_counter() - t_a) * 1e6)
                if cfg.nvml_sample_every > 0 and (i + 1) % cfg.nvml_sample_every == 0:
                    samples_telemetry.append(nvml.sample(t0_perf))

        samples_telemetry.append(nvml.sample(t0_perf))
        graph_split = measure_cuda_graph_split(fn) if (use_cuda and cfg.measure_graph_split) else None
    finally:
        nvml.close()

    stats = compute_timing_stats(samples_us, samples_telemetry, unit="us", graph_split=graph_split)
    methodology = {
        "l2_flush": {
            "enabled": bool(cfg.l2_flush and use_cuda),
            "buffer_bytes": active_flusher.buffer_bytes if active_flusher else 0,
            "device_l2_bytes": active_flusher.device_l2_bytes if active_flusher else 0,
        },
        "interleaved_ab": {
            "enabled": False,
            "warmup_iters": cfg.warmup_iters,
            "measured_iters": cfg.measured_iters,
        },
        "timer_backend": "cuda_graph_split" if graph_split is not None else ("cuda_event" if use_cuda else "cpu_chrono"),
    }
    return stats, methodology


def benchmark_interleaved_ab(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    config: BenchConfig | None = None,
    flusher: L2CacheFlusher | None = None,
) -> dict[str, Any]:
    """Run strictly interleaved A-B-A-B anti-noise timing with L2 flush before every call."""
    cfg = config or BenchConfig()
    cfg.validate()
    use_cuda = torch.cuda.is_available() if cfg.use_cuda is None else cfg.use_cuda
    active_flusher = (flusher or L2CacheFlusher(cfg.device_index)) if cfg.l2_flush and use_cuda else None
    nvml = NvmlSampler(cfg.device_index if use_cuda else None)
    t0_perf = time.perf_counter()
    samples_telemetry: list[ClockTempSample] = [nvml.sample(t0_perf)]

    samples_a_us: list[float] = []
    samples_b_us: list[float] = []

    try:
        for _ in range(cfg.warmup_iters):
            if cfg.l2_flush and active_flusher is not None:
                active_flusher.flush()
            fn_a()
            if cfg.l2_flush and active_flusher is not None:
                active_flusher.flush()
            fn_b()
        if use_cuda:
            torch.cuda.synchronize()

        if use_cuda:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            for i in range(cfg.measured_iters):
                # Alternate order on odd iterations (A-B then B-A) for full order-bias cancellation
                pair = (("A", fn_a, samples_a_us), ("B", fn_b, samples_b_us)) if i % 2 == 0 else (("B", fn_b, samples_b_us), ("A", fn_a, samples_a_us))
                for _, fn_cur, bucket in pair:
                    if cfg.l2_flush and active_flusher is not None:
                        active_flusher.flush()
                    ev_s.record()
                    fn_cur()
                    ev_e.record()
                    ev_e.synchronize()
                    bucket.append(ev_s.elapsed_time(ev_e) * 1000.0)
                if cfg.nvml_sample_every > 0 and (i + 1) % cfg.nvml_sample_every == 0:
                    samples_telemetry.append(nvml.sample(t0_perf))
        else:
            for i in range(cfg.measured_iters):
                pair = (("A", fn_a, samples_a_us), ("B", fn_b, samples_b_us)) if i % 2 == 0 else (("B", fn_b, samples_b_us), ("A", fn_a, samples_a_us))
                for _, fn_cur, bucket in pair:
                    t_a = time.perf_counter()
                    fn_cur()
                    bucket.append((time.perf_counter() - t_a) * 1e6)
                if cfg.nvml_sample_every > 0 and (i + 1) % cfg.nvml_sample_every == 0:
                    samples_telemetry.append(nvml.sample(t0_perf))

        samples_telemetry.append(nvml.sample(t0_perf))
        split_a = measure_cuda_graph_split(fn_a) if (use_cuda and cfg.measure_graph_split) else None
        split_b = measure_cuda_graph_split(fn_b) if (use_cuda and cfg.measure_graph_split) else None
    finally:
        nvml.close()

    stats_a = compute_timing_stats(samples_a_us, samples_telemetry, unit="us", graph_split=split_a)
    stats_b = compute_timing_stats(samples_b_us, samples_telemetry, unit="us", graph_split=split_b)
    ratios = np.asarray(samples_a_us, dtype=np.float64) / np.maximum(np.asarray(samples_b_us, dtype=np.float64), 1e-9)
    speedup_b_over_a = float(np.median(ratios))

    return {
        "timing_a": stats_a,
        "timing_b": stats_b,
        "speedup_b_over_a": round(speedup_b_over_a, 6),
        "speedup_ci": bootstrap_median_ci(ratios),
        "methodology": {
            "l2_flush": {
                "enabled": bool(cfg.l2_flush and use_cuda),
                "buffer_bytes": active_flusher.buffer_bytes if active_flusher else 0,
                "device_l2_bytes": active_flusher.device_l2_bytes if active_flusher else 0,
            },
            "interleaved_ab": {
                "enabled": True,
                "pattern": "ABBA",
                "warmup_iters": cfg.warmup_iters,
                "measured_iters": cfg.measured_iters,
            },
            "timer_backend": "cuda_graph_split" if (split_a or split_b) else ("cuda_event" if use_cuda else "cpu_chrono"),
        },
    }


def parse_vulkan_timestamp_output(output: str | dict[str, Any]) -> dict[str, Any]:
    """Parse Vulkan timestamp query output (JSON or key-value text) into canonical timing_stats."""
    samples_us: list[float] = []
    clock_samples: list[dict[str, Any]] = []

    if isinstance(output, dict) or output.lstrip().startswith("{"):
        payload = output if isinstance(output, dict) else loads_strict_json(output)
        if "samples_us" in payload:
            samples_us = [float(x) for x in payload["samples_us"]]
        elif "samples_ns" in payload:
            samples_us = [float(x) / 1000.0 for x in payload["samples_ns"]]
        elif "samples_ms" in payload:
            samples_us = [float(x) * 1000.0 for x in payload["samples_ms"]]
        elif "timestamps_ticks" in payload:
            period_ns = float(payload.get("timestamp_period_ns", 1.0))
            for pair in payload["timestamps_ticks"]:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    delta_ticks = float(pair[1]) - float(pair[0])
                    samples_us.append((delta_ticks * period_ns) / 1000.0)
                else:
                    samples_us.append((float(pair) * period_ns) / 1000.0)
        clock_samples = list(payload.get("clock_temp_samples", []))
    else:
        # Parse text lines like `vk_timestamp_ns=12345` or `vk_ticks=1000 period_ns=1.0`
        period_ns = 1.0
        m_period = re.search(r"timestamp_period_ns[=:]\s*([0-9eE.+\-]+)", output)
        if m_period:
            period_ns = float(m_period.group(1))
        for m in re.finditer(r"vk_timestamp_ns[=:]\s*([0-9eE.+\-]+)", output):
            samples_us.append(float(m.group(1)) / 1000.0)
        if not samples_us:
            for m in re.finditer(r"vk_ticks[=:]\s*([0-9eE.+\-]+)", output):
                samples_us.append((float(m.group(1)) * period_ns) / 1000.0)

    if not samples_us:
        raise ValueError("No Vulkan timestamp samples found in runner output")

    return compute_timing_stats(samples_us, clock_samples, unit="us")
