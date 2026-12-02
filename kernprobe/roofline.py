"""Attribute operator latency to measured memory, compute and launch ceilings."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from kernprobe.device import artifact_device_uuid
from kernprobe.markdown import literal_cell
from kernprobe.schema import finite_number as _finite, has_valid_timing

_BACKENDS = ("cuda", "vulkan", "cpu")
_MIB = 1024**2

_CEILINGS = (
    "measured_hbm_bw_gbps", "measured_fp32_tflops", "measured_fp16_tc_tflops", "measured_int8_tc_tflops",
    "measured_bf16_tc_tflops", "measured_fp8_tc_tflops", "measured_fp4_tc_tflops",
    "measured_dp4a_tops", "launch_floor_us",
)
_SUMMARY_FIELDS = {
    "hbm_bw_gbs": "measured_hbm_bw_gbps",
    "l2_bw_gbs": "measured_l2_bw_gbps",
    "fp16_tflops": "measured_fp16_tc_tflops",
    "fp32_tflops": "measured_fp32_tflops",
    "bf16_tflops": "measured_bf16_tc_tflops",
    "fp8_tflops": "measured_fp8_tc_tflops",
    "fp4_tflops": "measured_fp4_tc_tflops",
    "int8_tops": "measured_int8_tc_tflops",
    "dp4a_tops": "measured_dp4a_tops",
    "vram_copy_bw_gbs": "measured_vram_copy_bw_gbps",
    "launch_floor_us": "launch_floor_us",
}
_L2_FIELDS = (
    "l2_size_bytes", "l2_size_source", "l2_size_heuristic", "l2_size_empirical",
    "empirical_l2_bytes", "reported_l2_bytes", "heuristic_l2_bytes",
)
_COMPUTE_CEILING = {
    "fp32": "measured_fp32_tflops", "fp16": "measured_fp16_tc_tflops",
    "bf16": "measured_bf16_tc_tflops", "int8": "measured_int8_tc_tflops", "dp4a": "measured_dp4a_tops",
    "fp8": "measured_fp8_tc_tflops", "fp4": "measured_fp4_tc_tflops",
    "transform": "measured_fp32_tflops",
}
_COMPUTE_ALIASES = {
    "fp32_simt": "fp32", "simt_fp32": "fp32", "fp16_tc": "fp16", "fp16_tensor_core": "fp16",
    "bf16_tc": "bf16", "bf16_tensor_core": "bf16",
    "fp8_tc": "fp8", "fp8_tensor_core": "fp8", "fp4_tc": "fp4", "fp4_tensor_core": "fp4", "nvfp4": "fp4",
    "int8_tc": "int8", "int8_tensor_core": "int8", "int8_dp4a": "dp4a", "memory": "bandwidth",
}
_TIME_TO_US = {"ns": 0.001, "us": 1, "ms": 1000, "s": 1_000_000}
_INT8 = re.compile(r"\b(?:int8|i8|s8|mmq|q8 ?[01])\b", re.IGNORECASE | re.ASCII)
_FP16 = re.compile(r"\b(?:fp16|f16)\b", re.IGNORECASE | re.ASCII)
_BF16 = re.compile(r"\bbf16\b", re.IGNORECASE | re.ASCII)
_FP8 = re.compile(r"\b(?:fp8|e4m3|e5m2)\b", re.IGNORECASE | re.ASCII)
_FP4 = re.compile(r"\b(?:fp4|nvfp4|e2m1)\b", re.IGNORECASE | re.ASCII)


def _compute_dtype(op: dict) -> str:
    if op.get("compute_class") is not None:
        value = str(op["compute_class"]).lower().replace("-", "_")
        value = _COMPUTE_ALIASES.get(value, value)
        return value if value in _COMPUTE_CEILING or value in ("bandwidth", "mixed") else "unknown"
    kind = op["kind"].upper().replace("-", "_").removesuffix("_GATED")
    if kind.startswith("MOE_FFN_BLOCK"):
        return "mixed"
    if "GEMV" in kind.split("_"):
        return "dp4a" if kind.endswith("_INT8") else "bandwidth"
    if kind.startswith("MLA_ATTN_BLOCK"):
        return "fp32"
    if kind.startswith(("GQA_ATTN_BLOCK", "GDN_RECURRENT_BLOCK")):
        return "unknown"
    if kind.endswith(("_MMQ_INT8", "_MMQ")):
        return "int8"
    if kind.endswith("_GEMM_FP16"):
        return "fp16"
    if kind.endswith("_GEMM_FP32"):
        return "fp32"
    if re.search(r"(?:^|_)(?:FWHT|HADAMARD)(?:_|$)", kind):
        return "transform"
    if "NORM" in kind or "QUANT" in kind or kind in ("ELEMENTWISE", "ADD_RESIDUAL"):
        return "bandwidth"
    if kind.startswith(("LINEAR", "GEMM")):
        for field in (kind, op.get("dtype"), op["name"]):
            precision = str(field or "").replace("_", " ").replace("-", " ")
            if _INT8.search(precision):
                return "int8"
            if _FP4.search(precision):
                return "fp4"
            if _FP8.search(precision):
                return "fp8"
            if _BF16.search(precision):
                return "bf16"
            if _FP16.search(precision):
                return "fp16"
    return "unknown"


def _positive(value: Any) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def _check_device_fields(backend: str | None, index: int | None) -> None:
    if backend is not None and backend not in _BACKENDS:
        raise ValueError("Roofline backend must be cuda, vulkan or cpu")
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("Device index must be a nonnegative integer")


def _trace_device(
    trace: dict, rows: list[dict], backend: str | None, index: int | None, uuid: str | None,
) -> tuple[str | None, int | None, str | None]:
    declared_backend, declared_index = trace.get("backend"), trace.get("device_index")
    declared_uuid = artifact_device_uuid(trace)
    row_backends = set()
    for row in rows:
        row_backend = row.get("backend")
        _check_device_fields(row_backend, None)
        if row_backend is not None:
            row_backends.add(row_backend)
    if len(row_backends) > 1 or declared_backend is not None and row_backends - {declared_backend}:
        raise ValueError("Operator trace contains conflicting backends")
    declared_backend = declared_backend or next(iter(row_backends), None)
    _check_device_fields(declared_backend, declared_index)
    _check_device_fields(backend, index)
    requested_uuid = artifact_device_uuid({"uuid": uuid})
    if uuid is not None and requested_uuid is None:
        raise ValueError("Device UUID override cannot be empty")
    for label, declared, override in (
        ("backend", declared_backend, backend), ("device index", declared_index, index),
        ("device UUID", declared_uuid, requested_uuid),
    ):
        if declared is not None and override is not None and declared != override:
            raise ValueError(f"Legacy device override conflicts with trace {label}")
    backend = declared_backend or backend
    uuid = declared_uuid or requested_uuid
    if backend is None and uuid is None:
        raise ValueError("Operator trace has no backend or UUID; select its device with --backend and --device-index or --device-uuid")
    return backend, declared_index if declared_index is not None else index, uuid


def _row_device(row: dict) -> tuple[str, int] | None:
    backend = row.get("backend")
    index = row.get("device_index", row.get("index"))
    if backend not in _BACKENDS:
        return None
    if index is None and isinstance(row.get("id"), str):
        prefix = "vk" if backend == "vulkan" else backend
        match = re.match(rf"{prefix}([0-9]+)\.", row["id"])
        if match:
            index = int(match[1])
    _check_device_fields(backend, index)
    return (backend, index) if index is not None else None


def _select_calibration(
    profile: dict, index: int | None, backend: str | None, uuid: str | None,
) -> tuple[tuple[str, int, str | None], dict, dict, list[dict]]:
    _check_device_fields(backend, index)
    requested_uuid = artifact_device_uuid({"uuid": uuid})
    if uuid is not None and requested_uuid is None:
        raise ValueError("Device UUID cannot be empty")
    hardware = profile.get("hardware", {})
    if not isinstance(hardware, dict):
        raise ValueError("Benchmark hardware must be an object")
    rows = profile.get("benchmarks", [])
    devices = hardware.get("devices", [])
    summaries = profile.get("roofline_by_device", [])
    canonical = "roofline_summary_version" in profile
    if canonical and (type(profile["roofline_summary_version"]) is not int
                      or profile["roofline_summary_version"] != 1
                      or profile.get("schema_version") != "bench_report.v1"):
        raise ValueError("Unsupported inferpeak roofline_summary_version")
    flat = {} if canonical else profile.get("roofline") or {}
    if not isinstance(flat, dict) or any(
        not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries)
        for entries in (rows, devices, summaries)
    ):
        raise ValueError("Benchmark calibration metadata must contain objects and arrays of objects")
    is_report = profile.get("schema_version") == "bench_report.v1" or any(
        key in profile for key in ("benchmarks", "roofline_by_device", "roofline")
    )

    if not is_report:
        device_key = _row_device(profile)
        if device_key is None:
            raise ValueError("Inferpeak device profile requires backend and device_index")
        profile_backend, profile_index = device_key
        profile_uuid = artifact_device_uuid(profile)
        if backend is not None and profile_backend != backend:
            raise ValueError("Backend mismatch between profile and operator trace")
        if requested_uuid and profile_uuid != requested_uuid:
            raise ValueError("Device UUID mismatch between profile and operator trace")
        if index is not None and profile_index != index and not (profile_backend == "cuda" and requested_uuid):
            raise ValueError("Device index mismatch between profile and operator trace")
        calibration = profile.get("calibration") or {}
        if not isinstance(calibration, dict):
            raise ValueError("Device profile calibration must be an object")
        if any(field in calibration and calibration[field] != profile.get(field) for field in ("backend", "device_index")) or (
            artifact_device_uuid(calibration) not in (None, profile_uuid)
        ):
            raise ValueError("Conflicting device identity in profile calibration")
        return (*device_key, profile_uuid), {}, {**profile, **calibration}, []

    def group(records: list[dict]) -> dict[tuple[str, int], list[dict]]:
        grouped = defaultdict(list)
        for entry in records:
            key = _row_device(entry)
            if key is not None and backend in (None, key[0]) and (
                index in (None, key[1]) or (key[0] == "cuda" and requested_uuid)
            ):
                grouped[key].append(entry)
        return grouped

    metadata = group([*devices, *summaries, flat])
    by_row_device = {} if canonical else group(rows)
    candidates = {}
    for key in metadata.keys() | by_row_device.keys():
        known = {artifact_device_uuid(entry) for entry in metadata.get(key, [])} - {None}
        if not known:
            known = {artifact_device_uuid(entry) for entry in by_row_device.get(key, [])} - {None}
        if len(known) > 1:
            raise ValueError(f"Conflicting device UUIDs for {key[0]}:{key[1]} in benchmark report")
        known_uuid = next(iter(known), None)
        if requested_uuid is None or requested_uuid == known_uuid:
            candidates[key] = known_uuid
    if not candidates:
        if requested_uuid:
            raise ValueError("Device UUID mismatch between benchmark report and operator trace")
        raise ValueError("No benchmark calibration matches the trace backend and device index")
    if len(candidates) != 1:
        raise ValueError("Ambiguous benchmark calibration; specify the trace device index or UUID")
    (device_key, selected_uuid), = candidates.items()
    device = next((entry for entry in devices if _row_device(entry) == device_key), {})

    def matches_summary(entry: dict) -> bool:
        return _row_device(entry) == device_key and artifact_device_uuid(entry) == selected_uuid

    source = dict(flat) if matches_summary(flat) else {}
    source.update((field, source[name]) for name, field in _SUMMARY_FIELDS.items() if name in source)
    matched = [entry for entry in summaries if matches_summary(entry)]
    if len(matched) > 1:
        raise ValueError("Duplicate Roofline summaries for the selected device")
    if canonical and (not matched or "hbm_bw_gbs" not in matched[0] or "l2_size_source" not in matched[0]):
        raise ValueError("No canonical inferpeak Roofline summary matches the selected device")
    if matched:
        summary = matched[0]
        source.update((field, summary[key]) for key, field in _SUMMARY_FIELDS.items() if key in summary)
        source.update((field, summary[field]) for field in _L2_FIELDS if field in summary)
    if canonical:
        # The producer's missing measurements stay unavailable, even if raw
        # benchmark rows or a legacy flat summary could fill them.
        return (*device_key, selected_uuid), {}, source, []

    report_v1 = profile.get("schema_version") == "bench_report.v1"
    device_uuid = artifact_device_uuid(device)
    scoped_rows = [
        row for row in by_row_device.get(device_key, [])
        if (row_uuid := artifact_device_uuid(row)) == selected_uuid
        or row_uuid is None and device_uuid == selected_uuid
    ]
    scoped_rows = [
        row for row in scoped_rows
        if row.get("status", None if report_v1 else "pass") == "pass"
        and (has_valid_timing(row) if report_v1 or "timing" in row else True)
    ]
    return (*device_key, selected_uuid), device, source, scoped_rows


def _cache_cliff(ladder: dict[float, float], max_plateau_bytes: float) -> tuple[float, float] | None:
    sizes = sorted(ladder)
    plateau = max((size for size in sizes if _MIB / 4 <= size <= max_plateau_bytes),
                  key=ladder.__getitem__, default=None)
    if plateau is None:
        return None
    previous, bandwidth = plateau, ladder[plateau]
    for size in sizes[sizes.index(plateau) + 1:]:
        if ladder[size] < 0.70 * bandwidth:
            return previous, bandwidth
        previous = size
    return None


def _reduce_ceilings(source: dict, device: dict, rows: list[dict], backend: str) -> dict:
    if "measured_l2_bw_gbps" in source:
        source = {**source, "l2_read_gbps": source["measured_l2_bw_gbps"]}
    keys = (*_CEILINGS, "measured_vram_copy_bw_gbps", "l2_read_gbps", "empirical_l2_bytes")
    ceilings = {key: _positive(source.get(key)) for key in keys}

    def record(key: str, value: Any) -> None:
        measured = _positive(value)
        if measured is not None and key not in source:
            ceilings[key] = max(ceilings[key] or 0, measured)

    size = _positive(source.get("l2_size_bytes"))
    provenance = source.get("l2_size_source")
    heuristic = _positive(source.get("heuristic_l2_bytes"))
    reported = _positive(source.get("reported_l2_bytes"))
    if device.get("l2_size_heuristic") is True:
        heuristic = heuristic or _positive(device.get("l2_cache_bytes"))
    else:
        reported = reported or _positive(device.get("l2_cache_bytes"))
    if provenance == "heuristic" or source.get("l2_size_heuristic") is True:
        heuristic = heuristic or size or reported
        if "reported_l2_bytes" not in source:
            reported = None
    elif provenance == "reported":
        reported = reported or size
    if provenance == "empirical" or source.get("l2_size_empirical") is True:
        ceilings["empirical_l2_bytes"] = ceilings["empirical_l2_bytes"] or size

    # A nominal guess does not make a read cold. Match the legacy backend probe floors.
    cold_read_bytes = max((128 if backend == "cuda" else 64) * _MIB, 4 * (reported or 0))
    cold_copy_bytes = max(64 * _MIB, 2 * (reported or 0))
    canonical, ladder = {}, {}
    launch_id = {"cuda": ".launch.single", "vulkan": ".launch.single_submit", "cpu": ".launch.barrier_200x_amort"}[backend]

    for row in rows:
        bench_id = row.get("id", "")
        suite = row.get("suite")
        metrics = row.get("metrics") or {}
        for key in keys:
            record(key, metrics.get(key))
        shape = row.get("shape")
        shape = shape if isinstance(shape, dict) else {}
        bandwidth = _positive(metrics.get("achieved_bandwidth_gbps"))
        if suite == "transfer" and bandwidth is not None:
            byte_count = _positive(shape.get("bytes")) or 0
            if backend in ("cuda", "vulkan") and ".transfer.vram_d2d." in bench_id and byte_count >= cold_copy_bytes:
                key = "measured_vram_copy_bw_gbps"
                record(key, bandwidth)
                if ".transfer.vram_d2d.profile." in bench_id:
                    canonical[key] = max(canonical.get(key, 0), bandwidth)
                if backend == "vulkan":
                    record("measured_hbm_bw_gbps", bandwidth)
            elif backend == "cpu" and byte_count >= 64 * _MIB:
                if bench_id == "cpu0.transfer.profile_ddr":
                    record("measured_hbm_bw_gbps", bandwidth)
                elif ".transfer.memcpy." in bench_id:
                    record("measured_hbm_bw_gbps", 2 * bandwidth)
        if suite == "cache" and bandwidth is not None and ".cache.l1." not in bench_id and (
            backend != "cuda" or ".cache.read." in bench_id
        ):
            working_set = _positive(shape.get("working_set_bytes"))
            if working_set is not None:
                ladder[working_set] = max(ladder.get(working_set, 0), bandwidth)
            if working_set is not None and working_set >= cold_read_bytes:
                record("measured_hbm_bw_gbps", bandwidth)
        dtype = (row.get("dtype") or "").removesuffix("_tc")
        throughput = _positive(metrics.get("achieved_tflops"))
        if suite in ("gemm", "llm") and dtype in {"fp16", "bf16", "fp8", "fp4", "int8"} and metrics.get("compute_path") == "tensor_core":
            key = f"measured_{dtype}_tc_tflops"
            record(key, throughput)
            if backend == "cuda" and dtype in ("fp16", "int8") and bench_id.endswith(f".gemm.profile.{dtype}") and throughput:
                canonical[key] = max(canonical.get(key, 0), throughput)
        if suite == "gemm" and dtype == "fp32":
            record("measured_fp32_tflops", throughput)
        if dtype.endswith("_dp4a") or metrics.get("compute_path") == "dp4a":
            record("measured_dp4a_tops", throughput)
        if suite == "launch" and bench_id.endswith(launch_id):
            timing = row.get("timing") or {}
            median, scale = _positive(timing.get("median")), _TIME_TO_US.get(timing.get("unit"))
            if median is not None and scale is not None:
                record("launch_floor_us", median * scale)
    ceilings.update((key, value) for key, value in canonical.items() if key not in source)
    cliff = _cache_cliff(ladder, reported or cold_read_bytes / 2)
    if cliff is not None and (size in (None, cliff[0]) or "l2_size_bytes" not in source):
        record("empirical_l2_bytes", cliff[0])
        record("l2_read_gbps", cliff[1])
    empirical = ceilings["empirical_l2_bytes"]
    if empirical is not None:
        size, provenance = empirical, "empirical"
    elif reported is not None and size in (None, reported):
        size, provenance = reported, "reported"
    elif heuristic is not None and size in (None, heuristic):
        size, provenance = heuristic, "heuristic"
    else:
        provenance = "unknown" if size else "unavailable"
    ceilings.update(
        l2_size_bytes=size, l2_size_source=provenance, l2_size_heuristic=provenance == "heuristic",
        reported_l2_bytes=reported, heuristic_l2_bytes=heuristic,
    )
    return ceilings


def extract_hardware_ceilings(
    hw_profile: dict, device_index: int | None = None, backend: str | None = None, uuid: str | None = None,
) -> dict:
    """Resolve an inferpeak profile or benchmark report for a single device."""
    (backend, _, _), device, source, rows = _select_calibration(hw_profile, device_index, backend, uuid)
    return _reduce_ceilings(source, device, rows, backend)


def _ratio(numerator: float | None, denominator: float | None, *, scale: float = 1) -> float | None:
    if numerator is None or not denominator:
        return None
    return _finite(numerator / denominator * scale)


def _rate(work: float, ms: float, scale: float) -> float | None:
    return _ratio(work, ms * scale) if ms <= 1 else _ratio(work / scale, ms)


def _event_reference(ops: list[dict]) -> tuple[float | None, float]:
    """Average modeled ratios over covered op time, using summed event time for coverage."""
    max_ms = max(op["total_ms"] for op in ops)
    weights = [op["total_ms"] / max_ms for op in ops]
    covered = [(weight, op["modeled_ref_ratio"]) for weight, op in zip(weights, ops)
               if op["modeled_ref_ratio"] is not None]
    covered_time = math.fsum(weight for weight, _ in covered)
    if not covered_time:
        return None, 0.0
    peak_ratio = max(ratio for _, ratio in covered)
    weighted = math.fsum(weight * (ratio / peak_ratio) for weight, ratio in covered) if peak_ratio else 0.0
    return peak_ratio * min(weighted / covered_time, 1.0), 100 * (covered_time / math.fsum(weights))


def attribute_ops_roofline(
    hw_profile: dict, ops_trace: dict, *, backend: str | None = None, device_index: int | None = None,
    uuid: str | None = None,
) -> dict:
    """Rank summed per-op event measurements against one matching device calibration."""
    total_ms = _positive(ops_trace.get("total_ms"))
    raw_ops = ops_trace.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops or total_ms is None:
        raise ValueError("Operator trace requires a nonempty ops array and positive total_ms")
    for op in raw_ops:
        if not isinstance(op, dict) or not all(isinstance(op.get(key), str) and op[key] for key in ("name", "kind")):
            raise ValueError("Operator trace rows require a name and kind")
        if any(op.get(key) is not None and not isinstance(op[key], str) for key in ("execution", "compute_class")):
            raise ValueError("Operator trace execution and compute_class must be strings")
    backend, trace_index, uuid = _trace_device(ops_trace, raw_ops, backend, device_index, uuid)
    (backend, profile_index, uuid), device, source, rows = _select_calibration(hw_profile, trace_index, backend, uuid)
    index = profile_index if trace_index is None else trace_index
    ceilings = _reduce_ceilings(source, device, rows, backend)
    if all(ceilings[key] is None for key in (*_CEILINGS, "l2_read_gbps")):
        raise ValueError("No measured hardware ceilings found in the inferpeak input")
    bw = ceilings["measured_hbm_bw_gbps"]
    l2_cliff, l2_bw = ceilings["empirical_l2_bytes"], ceilings["l2_read_gbps"]
    l2_label = "empirical L2 boundary"
    if l2_cliff is None and ceilings["l2_size_source"] == "reported":
        l2_cliff = ceilings["reported_l2_bytes"]
        l2_label = "reported L2 boundary"
    memory = "RAM" if backend == "cpu" else "HBM"
    estimate_note = (
        "The per-call working set (working_set_bytes when supplied, otherwise bytes per call) "
        f"is compared with {l2_label} ({l2_cliff:,.0f} bytes) to choose a memory reference. "
        "Actual cache hits require hardware counters."
        if l2_cliff is not None and l2_bw is not None
        else f"L2 calibration is incomplete. The memory reference is {memory} where calibrated."
    )
    launch_floor = ceilings["launch_floor_us"]
    e2e_ms = _positive(ops_trace.get("e2e_ms"))
    if ops_trace.get("e2e_ms") is not None and (e2e_ms is None or e2e_ms < total_ms):
        raise ValueError("e2e_ms must cover the full stage and be at least the trace time")
    serialized = ops_trace.get("events_serialized")
    if "events_serialized" in ops_trace and type(serialized) is not bool:
        raise ValueError("events_serialized must be a boolean")

    ops = []
    for op in raw_ops:
        name = op["name"]
        calls, ms = op["calls"], _positive(op["total_ms"])
        byte_count, flops = _finite(op["bytes"]), _finite(op["flops"])
        if type(calls) is not int or _positive(calls) is None or ms is None or any(
            value is None or value < 0 for value in (byte_count, flops)
        ):
            raise ValueError(f"Invalid calls, time or work counters for op {name!r}")
        if ms > total_ms and not math.isclose(ms, total_ms, rel_tol=1e-9):
            raise ValueError(f"Op {name!r} duration exceeds the declared trace total")
        dtype = _compute_dtype(op)
        mixed = dtype == "mixed" or op.get("execution") == "cuda_cpu_moe"
        compute = None if mixed or op.get("execution") == "cublas_fp32" else ceilings.get(_COMPUTE_CEILING.get(dtype))
        avg_us = _ratio(ms, calls, scale=1000)
        achieved_bw = None if mixed else _rate(byte_count, ms, 1e6)
        achieved_compute = None if mixed else _rate(flops, ms, 1e9)
        bytes_per_call = byte_count / calls
        working_set_bytes = _positive(op.get("working_set_bytes")) or bytes_per_call
        l2_candidate = not mixed and l2_cliff is not None and l2_bw is not None and 0 < working_set_bytes <= l2_cliff
        hbm_ratio, l2_ratio = _ratio(achieved_bw, bw), _ratio(achieved_bw, l2_bw)
        tier_bw = l2_bw if l2_candidate else bw
        bandwidth_ratio = l2_ratio if l2_candidate else hbm_ratio
        compute_ratio = _ratio(achieved_compute, compute)
        intensity = None if mixed else _ratio(flops, byte_count)
        if not (byte_count or flops):
            intensity = 0.0
        ridge = _ratio(compute, tier_bw, scale=1000)
        references = {}
        if byte_count:
            references["bandwidth"] = bandwidth_ratio
        if flops and dtype != "bandwidth":
            references["compute"] = compute_ratio
        memory_scenarios = {}
        if not mixed and byte_count and ("compute" not in references or compute_ratio is not None):
            for tier, ratio in ((memory.lower(), hbm_ratio), ("l2", l2_ratio)):
                memory_scenarios[tier] = max(ratio, compute_ratio or 0) if ratio is not None else None
        bottleneck = None
        modeled_ref_ratio = None
        if references and all(value is not None for value in references.values()):
            bottleneck = max(references, key=references.get)
            modeled_ref_ratio = references[bottleneck]
        limiting_ratio = modeled_ref_ratio
        launch_ratio = None if mixed or not (byte_count or flops) else _ratio(launch_floor, avg_us)
        if limiting_ratio is not None and launch_ratio is not None and launch_ratio > limiting_ratio:
            bottleneck, limiting_ratio = "launch", launch_ratio

        share = min(ms, total_ms) / total_ms
        saved_share = share * (1 - min(limiting_ratio, 0.8) / 0.8) if limiting_ratio is not None else None
        trace_gain = _ratio(saved_share, 1 - saved_share, scale=100) if saved_share is not None else None
        e2e_gain = None
        if serialized is True and e2e_ms is not None and saved_share is not None:
            saved_e2e_share = saved_share * (total_ms / e2e_ms)
            e2e_gain = _ratio(saved_e2e_share, 1 - saved_e2e_share, scale=100)
        ops.append({
            **op, "time_share_pct": share * 100, "avg_us": avg_us, "achieved_gbps": achieved_bw,
            "bytes_per_call": bytes_per_call, "compute_dtype": "mixed" if mixed else dtype,
            "achieved_tflops": achieved_compute, "arithmetic_intensity": intensity,
            "memory_tier": None if mixed else "l2_candidate" if l2_candidate else memory.lower(),
            "estimate_note": estimate_note,
            "hbm_bandwidth_pct": _ratio(hbm_ratio, 1, scale=100) if backend != "cpu" else None,
            "ram_bandwidth_pct": _ratio(hbm_ratio, 1, scale=100) if backend == "cpu" else None,
            "l2_bandwidth_pct": _ratio(l2_ratio, 1, scale=100) if l2_candidate else None,
            "ridge_flops_per_byte": ridge, "bottleneck": bottleneck,
            "modeled_ref_ratio": modeled_ref_ratio,
            "modeled_ref_ratio_by_memory": memory_scenarios,
            "launch_ref_ratio": launch_ratio,
            "ceiling_pct": _ratio(limiting_ratio, 1, scale=100),
            "trace_local_gain_pct": trace_gain,
            **({"projected_e2e_gain_pct": e2e_gain} if e2e_ms is not None else {}),
        })
    if serialized is False or math.fsum(op["time_share_pct"] for op in ops) > 100 * (1 + 1e-9):
        for op in ops:
            op["trace_local_gain_pct"] = None
            if e2e_ms is not None:
                op["projected_e2e_gain_pct"] = None
    modeled_ref_ratio, coverage = _event_reference(ops)
    return {
        "model": ops_trace.get("model"), "mode": ops_trace.get("mode"), "total_ms": total_ms,
        "hardware": ceilings, "backend": backend, "device_index": index, "device_uuid": uuid, "e2e_ms": e2e_ms,
        "modeled_ref_ratio": modeled_ref_ratio, "modeled_ref_event_time_coverage_pct": coverage,
        "ops": sorted(ops, key=lambda op: op["total_ms"], reverse=True),
    }


def format_roofline_markdown(result: dict) -> str:
    memory = "RAM" if result["backend"] == "cpu" else "HBM"
    columns = (
        "total_ms", "time_share_pct", "avg_us", "bytes_per_call", "achieved_gbps", "achieved_tflops",
        "arithmetic_intensity", f"{memory.lower()}_bandwidth_pct", "l2_bandwidth_pct",
        "compute_dtype", "bottleneck", "modeled_ref_ratio", "trace_local_gain_pct",
    )
    tiers = {"l2_candidate": "L2 candidate", "hbm": "HBM reference", "ram": "RAM reference", None: "—"}
    lines = [
        "# Per-op Roofline", "",
        f"Calibration device {result['backend']}:{result['device_index']}.", "",
        f"Trace time {result['total_ms']:.4g} ms. Projected gains target 80% of the limiting ceiling.", "",
        "Modeled reference time / event time uses logical work and the selected memory reference. "
        "The aggregate covers modeled events and uses summed event time, which can include overlapping work.", "",
    ]
    if result["modeled_ref_ratio"] is not None:
        lines.extend([
            f"Aggregate reference ratio {result['modeled_ref_ratio']:.4g}× "
            f"over {result['modeled_ref_event_time_coverage_pct']:.3g}% of summed event time.", "",
        ])
    if result["ops"]:
        lines.extend([result["ops"][0]["estimate_note"], ""])
    headers = ("| Op | Memory reference | ms | Time % | µs/call | Bytes/call | Effective GB/s | TFLOP/s | FLOP/B | "
               f"{memory} ref % | L2 ref % | Compute class | Limit | Modeled ref / event | Trace-only gain % |")
    separators = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |"
    if result["e2e_ms"] is not None:
        headers += " E2E gain % |"
        separators += " ---: |"
        columns += ("projected_e2e_gain_pct",)
    lines.extend([headers, separators])
    for op in result["ops"]:
        name = literal_cell(op["name"])
        values = [op[col] for col in columns]
        cells = ["—" if value is None else f"{value:.4g}" if isinstance(value, (int, float)) else value for value in values]
        lines.append("| " + " | ".join([name, tiers[op["memory_tier"]], *cells]) + " |")
    return "\n".join(lines) + "\n"


def _ops_by_name(ops: list[dict]) -> dict[str, dict[tuple[str, str, str], dict]]:
    by_name = defaultdict(dict)
    for op in ops:
        name = op["name"]
        identity = op["kind"], op.get("execution") or "", op.get("compute_class") or ""
        if identity in by_name[name]:
            raise ValueError(f"Duplicate operator trace entry: {name!r} {identity!r}")
        by_name[name][identity] = op
    return by_name


def _verdict(delta: float) -> str:
    if delta > 0:
        return "regression"
    if delta < 0:
        return "improvement"
    return "unchanged"


def diff_ops_roofline(
    hw_profile: dict, base_trace: dict, target_trace: dict, *, backend: str | None = None,
    device_index: int | None = None, uuid: str | None = None,
) -> dict:
    """Compare operator times and ceiling attribution across two traces."""
    base = attribute_ops_roofline(hw_profile, base_trace, backend=backend, device_index=device_index, uuid=uuid)
    target = attribute_ops_roofline(hw_profile, target_trace, backend=backend, device_index=device_index, uuid=uuid)
    base_ops, target_ops = _ops_by_name(base["ops"]), _ops_by_name(target["ops"])
    rows, logical_ops = [], []

    def append_row(name: str, before: dict, after: dict) -> None:
        base_ms, target_ms = before.get("total_ms", 0), after.get("total_ms", 0)
        delta = target_ms - base_ms
        base_limit, target_limit = before.get("bottleneck"), after.get("bottleneck")
        rows.append({
            "name": name, "base_kind": before.get("kind"), "target_kind": after.get("kind"),
            "base_execution": before.get("execution"), "target_execution": after.get("execution"),
            "base_compute_class": before.get("compute_class"), "target_compute_class": after.get("compute_class"),
            "base_ms": base_ms, "target_ms": target_ms, "delta_ms": delta,
            "speedup": _ratio(base_ms, target_ms) if base_ms else None,
            "base_ceiling_pct": before.get("ceiling_pct"), "target_ceiling_pct": after.get("ceiling_pct"),
            "bottleneck_shift": (
                f"{base_limit or 'unknown'} → {target_limit or 'unknown'}"
                if before and after and base_limit != target_limit else None
            ),
            "verdict": _verdict(delta),
        })

    for name in sorted(base_ops.keys() | target_ops.keys()):
        before, after = base_ops.get(name, {}), target_ops.get(name, {})
        if max(len(before), len(after)) > 1:
            base_ms = _finite(sum(op["total_ms"] for op in before.values()))
            target_ms = _finite(sum(op["total_ms"] for op in after.values()))
            logical_ops.append({
                "name": name, "base_ms": base_ms, "target_ms": target_ms,
                "delta_ms": target_ms - base_ms if base_ms is not None and target_ms is not None else None,
            })
        for identity in sorted(before.keys() & after.keys()):
            append_row(name, before.pop(identity), after.pop(identity))
        for kind in sorted({key[0] for key in before} & {key[0] for key in after}):
            left = [key for key in before if key[0] == kind]
            right = [key for key in after if key[0] == kind]
            if len(left) == len(right) == 1:
                append_row(name, before.pop(left[0]), after.pop(right[0]))
        # Older traces encode kernel changes in kind itself.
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
        "base_device": {key: base[key] for key in ("backend", "device_index", "device_uuid")},
        "target_device": {key: target[key] for key in ("backend", "device_index", "device_uuid")},
        "base_ms": base_ms, "target_ms": target_ms, "delta_ms": delta,
        "speedup": _ratio(base_ms, target_ms), "delta_pct": _ratio(delta, base_ms, scale=100),
        "verdict": _verdict(delta), "ops": sorted(rows, key=lambda op: abs(op["delta_ms"]), reverse=True),
        "logical_ops": logical_ops,
    }


def format_roofline_diff_markdown(diff: dict) -> str:
    def cell(value: str | float | None) -> str:
        if value is None:
            return "—"
        if isinstance(value, str):
            return literal_cell(value)
        return f"{value:.4g}"

    lines = [
        "# Roofline Diff", "",
        f"Base {cell(diff['base_model'])} ({cell(diff['base_mode'])}), "
        f"target {cell(diff['target_model'])} ({cell(diff['target_mode'])}).", "",
        f"Total {diff['base_ms']:.4g} → {diff['target_ms']:.4g} ms "
        f"(delta {cell(diff['delta_pct'])}%, speedup {cell(diff['speedup'])}×, **{diff['verdict']}**).", "",
        "| Op | Base dispatch | Target dispatch | Base ms | Target ms | Δ ms | Speedup | Base limiting ref % | Target limiting ref % | Bottleneck shift | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in diff["ops"]:
        dispatches = [
            cell(" / ".join(row[f"{side}_{key}"] for key in ("kind", "execution", "compute_class") if row[f"{side}_{key}"]) or None)
            for side in ("base", "target")
        ]
        values = [cell(row["name"]), *dispatches, cell(row["base_ms"]), cell(row["target_ms"])]
        values.extend([
            f"{row['delta_ms']:+.4g}", f"{row['speedup']:.4g}×" if row["speedup"] is not None else "—",
            cell(row["base_ceiling_pct"]), cell(row["target_ceiling_pct"]), cell(row["bottleneck_shift"]),
            f"**{row['verdict']}**" if row["verdict"] != "unchanged" else "unchanged",
        ])
        lines.append("| " + " | ".join(values) + " |")
    if diff["logical_ops"]:
        lines.extend(["", "Summed event times across dispatch variants", "",
                      "| Op | Base ms | Target ms | Δ ms |", "| --- | ---: | ---: | ---: |"])
        for row in diff["logical_ops"]:
            lines.append("| " + " | ".join(cell(row[key]) for key in ("name", "base_ms", "target_ms", "delta_ms")) + " |")
    return "\n".join(lines) + "\n"
