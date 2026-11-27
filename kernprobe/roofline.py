"""Attribute operator latency to measured memory, compute and launch ceilings."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from kernprobe.device import normalize_device_uuid

_CEILINGS = (
    "measured_hbm_bw_gbps", "measured_fp16_tc_tflops", "measured_int8_tc_tflops", "launch_floor_us",
)
_TIME_TO_US = {"ns": 0.001, "us": 1, "ms": 1000, "s": 1_000_000}
_INT8 = re.compile(r"\b(?:int8|i8|s8|mmq|q8 ?[01])\b", re.IGNORECASE | re.ASCII)
_FP16 = re.compile(r"\b(?:fp16|f16|bf16)\b", re.IGNORECASE | re.ASCII)


def _compute_dtype(op: dict) -> str:
    kind = op["kind"].upper().replace("-", "_")
    if kind.startswith("MOE_FFN_BLOCK"):
        return "mixed"
    if "GEMV" in kind.split("_"):
        return "dp4a" if kind.endswith("_INT8") else "bandwidth"
    if re.search(r"(?:^|_)(?:FWHT|HADAMARD)(?:_|$)", kind):
        return "transform"
    if "NORM" in kind or "QUANT" in kind:
        return "bandwidth"
    # Quantized KV storage does not make the attention or recurrent math INT8.
    if kind.startswith(("GQA_ATTN_BLOCK", "GDN_RECURRENT_BLOCK")):
        return "fp16"
    for field in (kind, op.get("dtype"), op["name"]):
        precision = (field or "").replace("_", " ").replace("-", " ")
        if _INT8.search(precision):
            return "int8"
        if _FP16.search(precision):
            return "fp16"
    return "fp16"


def _positive(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def extract_hardware_ceilings(
    hw_profile: dict, device_index: int = 0, backend: str | None = None,
) -> dict[str, float | None]:
    """Resolve ceilings from a device profile or inferpeak's benchmark measurements."""
    source = {**hw_profile, **(hw_profile.get("roofline") or {}), **(hw_profile.get("calibration") or {})}
    ceilings = {key: _positive(source.get(key)) for key in _CEILINGS}
    ceilings["empirical_l2_bytes"] = _positive(source.get("empirical_l2_bytes"))
    ceilings["l2_read_gbps"] = _positive(source.get("measured_l2_bw_gbps")) or _positive(source.get("l2_read_gbps"))
    rows = [
        row for row in hw_profile.get("benchmarks", [])
        if row.get("device_index", 0) == device_index and row.get("status", "pass") == "pass"
    ]
    for candidate in (backend,) if backend else ("cuda", "vulkan"):
        device_rows = [row for row in rows if row.get("backend") == candidate]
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
        dtype = row.get("dtype", "").removesuffix("_tc")
        if suite in ("gemm", "llm") and dtype in {"fp16", "int8"} and metrics.get("compute_path") == "tensor_core":
            record(f"measured_{dtype}_tc_tflops", metrics.get("achieved_tflops"))
        if bench_id.endswith(".launch.single"):
            timing = row.get("timing") or {}
            median, scale = _positive(timing.get("median")), _TIME_TO_US.get(timing.get("unit"))
            if median is not None and scale is not None:
                record("launch_floor_us", median * scale)
    return ceilings


def _hardware_for_trace(hw_profile: dict, trace: dict) -> tuple[int, str | None]:
    if trace.get("backend") and hw_profile.get("backend") and trace["backend"] != hw_profile["backend"]:
        raise ValueError("Backend mismatch between profile and operator trace")
    backend = trace.get("backend") or hw_profile.get("backend")
    index = trace.get("device_index", hw_profile.get("device_index", 0))
    trace_uuid = trace.get("device_uuid")
    profile_uuid = hw_profile.get("device_uuid")
    if trace_uuid and profile_uuid:
        normalized = normalize_device_uuid(trace_uuid)
        if normalized is None or normalized != normalize_device_uuid(profile_uuid):
            raise ValueError("Device UUID mismatch between profile and operator trace")
    devices = hw_profile.get("hardware", {}).get("devices", [])
    if trace_uuid and devices:
        candidates = [d for d in devices if (backend is None or d.get("backend") == backend) and d.get("device_uuid")]
        if candidates:
            normalized = normalize_device_uuid(trace_uuid)
            matches = [d for d in candidates if normalized and normalize_device_uuid(d["device_uuid"]) == normalized]
            # CUDA and Vulkan can report the same physical GPU.
            matches.sort(key=lambda d: (d.get("backend") != (backend or "cuda"), d.get("index") != index))
            if not matches:
                raise ValueError("Device UUID mismatch between benchmark report and operator trace")
            index, backend = matches[0]["index"], matches[0]["backend"]
    return index, backend


def attribute_ops_roofline(hw_profile: dict, ops_trace: dict) -> dict:
    """Rank summed per-op measurements and project one-op-at-a-time throughput gains."""
    index, backend = _hardware_for_trace(hw_profile, ops_trace)
    ceilings = extract_hardware_ceilings(hw_profile, index, backend)
    if all(ceilings[key] is None for key in _CEILINGS):
        raise ValueError("No measured hardware ceilings found in the inferpeak input")
    bw = ceilings["measured_hbm_bw_gbps"]
    l2_cliff, l2_bw = ceilings["empirical_l2_bytes"], ceilings["l2_read_gbps"]
    estimate_note = (
        "The per-call working set (working_set_bytes when supplied, otherwise bytes per call) "
        f"is compared with empirical_l2_bytes ({l2_cliff:,.0f} bytes). "
        "Actual cache hits require hardware counters."
        if l2_cliff is not None and l2_bw is not None
        else "L2 calibration is incomplete, so bandwidth is referenced to HBM."
    )
    launch_floor = ceilings["launch_floor_us"]
    total_ms = ops_trace.get("total_ms")
    raw_ops = ops_trace.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops or not _positive(total_ms):
        raise ValueError("Operator trace requires a nonempty ops array and positive total_ms")
    e2e_ms = ops_trace.get("e2e_ms")
    if e2e_ms is not None and (_positive(e2e_ms) is None or e2e_ms < total_ms):
        raise ValueError("e2e_ms must cover the full stage and be at least the trace time")

    ops = []
    for op in raw_ops:
        name = op["name"]
        calls, ms, byte_count, flops = op["calls"], op["total_ms"], op["bytes"], op["flops"]
        if not (isinstance(calls, int) and calls > 0 and _positive(ms)
                and all(math.isfinite(n) and n >= 0 for n in (byte_count, flops))):
            raise ValueError(f"Invalid calls, time or work counters for op {name!r}")
        dtype = _compute_dtype(op)
        compute = ceilings.get(f"measured_{dtype}_tc_tflops")
        avg_us, achieved_bw, achieved_compute = ms * 1000 / calls, byte_count / (ms * 1e6), flops / (ms * 1e9)
        bytes_per_call = byte_count / calls
        working_set_bytes = _positive(op.get("working_set_bytes")) or bytes_per_call
        l2_candidate = l2_cliff is not None and l2_bw is not None and 0 < working_set_bytes <= l2_cliff
        hbm_ratio = achieved_bw / bw if bw else None
        tier_bw = l2_bw if l2_candidate else bw
        bandwidth_util = achieved_bw / tier_bw if tier_bw else None
        intensity = flops / byte_count if byte_count else (None if flops else 0.0)
        ridge = compute * 1000 / tier_bw if compute and tier_bw else None
        bandwidth_op = dtype in ("dp4a", "bandwidth", "mixed", "transform")
        if bandwidth_op:
            bottleneck, utilization = ("bandwidth", bandwidth_util) if byte_count else (None, None)
        elif launch_floor is not None and avg_us < launch_floor * 1.5:
            bottleneck, utilization = "launch", launch_floor / avg_us
        elif byte_count and (not flops or (ridge is not None and intensity < ridge)):
            bottleneck, utilization = "bandwidth", bandwidth_util
        elif flops and (not byte_count or ridge is not None):
            bottleneck, utilization = "compute", achieved_compute / compute if compute else None
        else:
            bottleneck, utilization = None, None

        share = ms / total_ms
        trace_gain = None
        e2e_gain = None
        if utilization is not None:
            # Scale this op's time by achieved / target rate and apply Amdahl's law.
            saved_ms = min(ms, total_ms) * (1 - min(utilization / 0.8, 1.0))
            if saved_ms < total_ms:
                trace_gain = 100 * saved_ms / (total_ms - saved_ms)
            if e2e_ms is not None and saved_ms < e2e_ms:
                e2e_gain = 100 * saved_ms / (e2e_ms - saved_ms)
        ops.append({
            **op, "time_share_pct": share * 100, "avg_us": avg_us, "achieved_gbps": achieved_bw,
            "bytes_per_call": bytes_per_call, "compute_dtype": dtype,
            "achieved_tflops": achieved_compute, "arithmetic_intensity": intensity,
            "memory_tier": "l2_candidate" if l2_candidate else "hbm", "estimate_note": estimate_note,
            "hbm_bandwidth_pct": hbm_ratio * 100 if hbm_ratio is not None else None,
            "l2_bandwidth_pct": achieved_bw / l2_bw * 100 if l2_candidate else None,
            "ridge_flops_per_byte": ridge, "bottleneck": bottleneck,
            "ceiling_pct": utilization * 100 if utilization is not None else None,
            "trace_local_gain_pct": trace_gain,
            **({"projected_e2e_gain_pct": e2e_gain} if e2e_ms is not None else {}),
        })
    return {
        "model": ops_trace.get("model"), "mode": ops_trace.get("mode"), "total_ms": total_ms,
        "hardware": ceilings, "device_index": index, "e2e_ms": e2e_ms,
        "ops": sorted(ops, key=lambda op: op["total_ms"], reverse=True),
    }


def format_roofline_markdown(result: dict) -> str:
    columns = (
        "total_ms", "time_share_pct", "avg_us", "bytes_per_call", "achieved_gbps", "achieved_tflops",
        "arithmetic_intensity", "hbm_bandwidth_pct", "l2_bandwidth_pct",
        "bottleneck", "ceiling_pct", "trace_local_gain_pct",
    )
    tiers = {"l2_candidate": "L2 candidate", "hbm": "HBM-dominant"}
    lines = [
        "# Per-op Roofline", "",
        f"Trace time {result['total_ms']:.4g} ms. Projected gains target 80% of the limiting ceiling.", "",
    ]
    if result["ops"]:
        lines.extend([result["ops"][0]["estimate_note"], ""])
    headers = "| Op | Memory tier | ms | Time % | µs/call | Bytes/call | Effective GB/s | TFLOP/s | FLOP/B | HBM ref % | L2 ref % | Limit | Ceiling % | Trace-only gain % |"
    separators = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"
    if result["e2e_ms"] is not None:
        headers += " E2E gain % |"
        separators += " ---: |"
        columns += ("projected_e2e_gain_pct",)
    lines.extend([headers, separators])
    for op in result["ops"]:
        name = op["name"].replace("|", "\\|").replace("\n", " ")
        values = [op[col] for col in columns]
        cells = ["—" if value is None else f"{value:.4g}" if isinstance(value, (int, float)) else value for value in values]
        lines.append("| " + " | ".join([name, tiers[op["memory_tier"]], *cells]) + " |")
    return "\n".join(lines) + "\n"


def _ops_by_name(ops: list[dict]) -> dict[str, dict[str, dict]]:
    by_name = defaultdict(dict)
    for op in ops:
        name, kind = op["name"], op["kind"]
        if kind in by_name[name]:
            raise ValueError(f"Duplicate operator trace entry: {name!r} ({kind})")
        by_name[name][kind] = op
    return by_name


def _verdict(delta: float) -> str:
    if delta > 0:
        return "regression"
    if delta < 0:
        return "improvement"
    return "unchanged"


def diff_ops_roofline(hw_profile: dict, base_trace: dict, target_trace: dict) -> dict:
    """Compare operator times and ceiling attribution across two traces."""
    base = attribute_ops_roofline(hw_profile, base_trace)
    target = attribute_ops_roofline(hw_profile, target_trace)
    base_ops, target_ops = _ops_by_name(base["ops"]), _ops_by_name(target["ops"])
    rows = []

    def append_row(name: str, before: dict, after: dict) -> None:
        base_ms, target_ms = before.get("total_ms", 0), after.get("total_ms", 0)
        delta = target_ms - base_ms
        base_limit, target_limit = before.get("bottleneck"), after.get("bottleneck")
        rows.append({
            "name": name, "base_kind": before.get("kind"), "target_kind": after.get("kind"),
            "base_ms": base_ms, "target_ms": target_ms, "delta_ms": delta,
            "speedup": base_ms / target_ms if base_ms and target_ms else None,
            "base_ceiling_pct": before.get("ceiling_pct"), "target_ceiling_pct": after.get("ceiling_pct"),
            "bottleneck_shift": (
                f"{base_limit or 'unknown'} → {target_limit or 'unknown'}"
                if before and after and base_limit != target_limit else None
            ),
            "verdict": _verdict(delta),
        })

    for name in sorted(base_ops.keys() | target_ops.keys()):
        before, after = base_ops.get(name, {}), target_ops.get(name, {})
        for kind in sorted(before.keys() & after.keys()):
            append_row(name, before.pop(kind), after.pop(kind))
        # A unique unmatched pair also represents the same op after a kernel change.
        if len(before) == len(after) == 1:
            append_row(name, before.popitem()[1], after.popitem()[1])
        for op in before.values():
            append_row(name, op, {})
        for op in after.values():
            append_row(name, {}, op)

    base_ms, target_ms = base["total_ms"], target["total_ms"]
    delta = target_ms - base_ms
    return {
        "base_model": base["model"], "target_model": target["model"],
        "base_mode": base["mode"], "target_mode": target["mode"],
        "base_ms": base_ms, "target_ms": target_ms, "delta_ms": delta,
        "speedup": base_ms / target_ms, "delta_pct": delta / base_ms * 100,
        "verdict": _verdict(delta), "ops": sorted(rows, key=lambda op: abs(op["delta_ms"]), reverse=True),
    }


def format_roofline_diff_markdown(diff: dict) -> str:
    def cell(value: str | float | None) -> str:
        if value is None:
            return "—"
        if isinstance(value, str):
            return value.replace("|", "\\|").replace("\n", " ")
        return f"{value:.4g}"

    lines = [
        "# Roofline Diff", "",
        f"Base {cell(diff['base_model'])} ({cell(diff['base_mode'])}), "
        f"target {cell(diff['target_model'])} ({cell(diff['target_mode'])}).", "",
        f"Total {diff['base_ms']:.4g} → {diff['target_ms']:.4g} ms "
        f"({diff['delta_pct']:+.2f}%, {diff['speedup']:.4g}×, **{diff['verdict']}**).", "",
        "| Op | Base kind | Target kind | Base ms | Target ms | Δ ms | Speedup | Base ceiling % | Target ceiling % | Bottleneck shift | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in diff["ops"]:
        values = [cell(row[key]) for key in ("name", "base_kind", "target_kind", "base_ms", "target_ms")]
        values.extend([
            f"{row['delta_ms']:+.4g}", f"{row['speedup']:.4g}×" if row["speedup"] is not None else "—",
            cell(row["base_ceiling_pct"]), cell(row["target_ceiling_pct"]), cell(row["bottleneck_shift"]),
            f"**{row['verdict']}**" if row["verdict"] != "unchanged" else "unchanged",
        ])
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"
