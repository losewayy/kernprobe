"""Attribute operator latency to measured memory, compute and launch ceilings."""

from __future__ import annotations

import math
import re
from typing import Any

_CEILINGS = (
    "measured_hbm_bw_gbps", "measured_fp16_tc_tflops", "measured_int8_tc_tflops", "launch_floor_us",
)
_TIME_TO_US = {"ns": 0.001, "us": 1, "ms": 1000, "s": 1_000_000}
_INT8 = re.compile(r"\b(?:int8|i8|s8)\b", re.IGNORECASE | re.ASCII)


def _positive(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def extract_hardware_ceilings(hw_profile: dict, device_index: int = 0) -> dict[str, float | None]:
    """Resolve ceilings from a device profile or inferpeak's benchmark measurements."""
    source = {**hw_profile, **(hw_profile.get("roofline") or {}), **(hw_profile.get("calibration") or {})}
    ceilings = {key: _positive(source.get(key)) for key in _CEILINGS}
    ceilings["empirical_l2_bytes"] = _positive(source.get("empirical_l2_bytes"))
    ceilings["l2_read_gbps"] = _positive(source.get("measured_l2_bw_gbps")) or _positive(source.get("l2_read_gbps"))
    rows = [
        row for row in hw_profile.get("benchmarks", [])
        if row.get("device_index", 0) == device_index and row.get("status", "pass") == "pass"
    ]
    for backend in ("cuda", "vulkan"):
        device_rows = [row for row in rows if row.get("backend") == backend]
        if device_rows:
            rows = device_rows
            break
    else:
        rows = [row for row in rows if not row.get("backend")]

    def record(key: str, value: Any) -> None:
        measured = _positive(value)
        if measured is not None and not _positive(source.get(key)):
            ceilings[key] = max(ceilings[key] or 0, measured)

    for row in rows:
        bench_id = row.get("id", "")
        suite = row.get("suite")
        metrics = row.get("metrics") or {}
        for key in _CEILINGS:
            record(key, metrics.get(key))
        shape = row.get("shape") or {}
        if (
            ".vram_d2d." in bench_id and shape.get("bytes", 0) >= 64 * 1024**2
            or suite == "cache" and shape.get("working_set_bytes", 0) >= 128 * 1024**2
        ):
            record("measured_hbm_bw_gbps", metrics.get("achieved_bandwidth_gbps"))
        if suite == "gemm" and row.get("dtype") in {"fp16", "int8"}:
            record(f"measured_{row['dtype']}_tc_tflops", metrics.get("achieved_tflops"))
        if bench_id.endswith(".launch.single"):
            timing = row.get("timing") or {}
            median, scale = _positive(timing.get("median")), _TIME_TO_US.get(timing.get("unit"))
            if median is not None and scale is not None:
                record("launch_floor_us", median * scale)
    return ceilings


def attribute_ops_roofline(hw_profile: dict, ops_trace: dict) -> dict:
    """Rank summed per-op measurements and project one-op-at-a-time throughput gains."""
    ceilings = extract_hardware_ceilings(hw_profile, ops_trace.get("device_index", 0))
    if all(ceilings[key] is None for key in _CEILINGS):
        raise ValueError("No measured hardware ceilings found in the inferpeak input")
    bw = ceilings["measured_hbm_bw_gbps"]
    l2_cliff, l2_bw = ceilings["empirical_l2_bytes"], ceilings["l2_read_gbps"]
    estimate_note = (
        f"Working-set estimate compares summed trace bytes with the empirical L2 cliff ({l2_cliff:,.0f} bytes). "
        "Actual cache hits require hardware counters."
        if l2_cliff is not None and l2_bw is not None
        else "L2 calibration is incomplete, so bandwidth is referenced to HBM."
    )
    launch_floor = ceilings["launch_floor_us"]
    total_ms = ops_trace.get("total_ms")
    raw_ops = ops_trace.get("ops")
    if not isinstance(raw_ops, list) or not _positive(total_ms):
        raise ValueError("Operator trace requires an ops array and positive total_ms")

    ops = []
    for op in raw_ops:
        name, kind = op["name"], op["kind"]
        calls, ms, byte_count, flops = op["calls"], op["total_ms"], op["bytes"], op["flops"]
        if not (isinstance(calls, int) and calls > 0 and _positive(ms)
                and all(math.isfinite(n) and n >= 0 for n in (byte_count, flops))):
            raise ValueError(f"Invalid calls, time or work counters for op {name!r}")
        precision = f"{op.get('dtype', '')} {kind} {name}".replace("_", " ").replace("-", " ")
        dtype = "int8" if _INT8.search(precision) else "fp16"
        compute = ceilings[f"measured_{dtype}_tc_tflops"]
        avg_us, achieved_bw, achieved_compute = ms * 1000 / calls, byte_count / (ms * 1e6), flops / (ms * 1e9)
        l2_candidate = l2_cliff is not None and l2_bw is not None and byte_count <= l2_cliff
        hbm_ratio = achieved_bw / bw if bw else None
        intensity = flops / byte_count if byte_count else (None if flops else 0.0)
        ridge = compute * 1000 / bw if compute and bw else None
        if launch_floor is not None and avg_us < launch_floor * 1.5:
            bottleneck, utilization = "launch", launch_floor / avg_us
        elif byte_count and (not flops or (ridge is not None and intensity < ridge)):
            bottleneck, utilization = "bandwidth", hbm_ratio
        elif flops and (not byte_count or ridge is not None):
            bottleneck, utilization = "compute", achieved_compute / compute if compute else None
        else:
            bottleneck, utilization = None, None

        share = ms / total_ms
        gain = None
        if utilization is not None:
            # Scale this op's time by achieved / target rate and apply Amdahl's law.
            new_time = 1 - min(share, 1.0) * (1 - min(utilization / 0.8, 1.0))
            gain = (1 / new_time - 1) * 100 if new_time > 0 else None
        ops.append({
            **op, "time_share_pct": share * 100, "avg_us": avg_us, "achieved_gbps": achieved_bw,
            "achieved_tflops": achieved_compute, "arithmetic_intensity": intensity,
            "memory_tier": "l2_candidate" if l2_candidate else "hbm", "estimate_note": estimate_note,
            "hbm_bandwidth_pct": hbm_ratio * 100 if hbm_ratio is not None else None,
            "l2_bandwidth_pct": achieved_bw / l2_bw * 100 if l2_candidate else None,
            "ridge_flops_per_byte": ridge, "bottleneck": bottleneck,
            "ceiling_pct": utilization * 100 if utilization is not None else None,
            "projected_e2e_gain_pct": gain,
        })
    return {
        "model": ops_trace.get("model"), "mode": ops_trace.get("mode"), "total_ms": total_ms,
        "hardware": ceilings, "ops": sorted(ops, key=lambda op: op["total_ms"], reverse=True),
    }


def format_roofline_markdown(result: dict) -> str:
    columns = (
        "total_ms", "time_share_pct", "avg_us", "achieved_gbps", "achieved_tflops",
        "arithmetic_intensity", "hbm_bandwidth_pct", "l2_bandwidth_pct",
        "bottleneck", "ceiling_pct", "projected_e2e_gain_pct",
    )
    tiers = {"l2_candidate": "L2 candidate", "hbm": "HBM-dominant"}
    lines = [
        "# Per-op Roofline", "",
        f"Total time {result['total_ms']:.4g} ms. Projected gains target 80% of the limiting ceiling.", "",
    ]
    if result["ops"]:
        lines.extend([result["ops"][0]["estimate_note"], ""])
    lines.extend([
        "| Op | Memory tier | ms | Time % | µs/call | Effective GB/s | TFLOP/s | FLOP/B | HBM ref % | L2 ref % | Limit | Ceiling % | E2E gain % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ])
    for op in result["ops"]:
        name = op["name"].replace("|", "\\|").replace("\n", " ")
        values = [op[col] for col in columns]
        cells = ["—" if value is None else f"{value:.4g}" if isinstance(value, (int, float)) else value for value in values]
        lines.append("| " + " | ".join([name, tiers[op["memory_tier"]], *cells]) + " |")
    return "\n".join(lines) + "\n"
