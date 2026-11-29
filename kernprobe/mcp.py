"""MCP stdio server for kernprobe (newline-delimited JSON-RPC 2.0, modeled after spawnfate)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

import torch

from kernprobe import __version__
from kernprobe.adversarial import check_cuda_graph_safety, generate_adversarial_suite
from kernprobe.auditor import AuditThresholds, audit_tensors
from kernprobe.compare import compare_reports, format_compare_markdown
from kernprobe.device import DeviceSelectionError, device_context, device_metadata, graph_split_status, resolve_device
from kernprobe.engine_audit import format_engine_diff_markdown, run_engine_diff
from kernprobe.roofline import attribute_ops_roofline, format_roofline_markdown
from kernprobe.runners import load_callable
from kernprobe.schema import SCHEMA_PATH, loads_strict_json, read_json_object, utc_now_iso, validate_report
from kernprobe.selftest.suite import run_fault_injection_suite
from kernprobe.telemetry import collect_hardware_info
from kernprobe.timing import BenchConfig, benchmark_interleaved_ab, benchmark_single


def list_tools() -> list[dict[str, Any]]:
    kernel_device = {
        "type": ["string", "integer"],
        "description": "auto, cpu, cuda, cuda:N, or a nonnegative CUDA device index",
        "default": "auto",
    }
    return [
        {
            "name": "probe_hardware",
            "description": (
                "Inspect local GPU/CPU hardware capabilities, CUDA compute capability, "
                "L2 cache size, and live NVML telemetry (clocks, temperature, power, throttle state)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "device": {"type": "integer", "minimum": 0, "default": 0},
                },
            },
        },
        {
            "name": "audit_kernel",
            "description": (
                "Run adversarial differential verification of a GPU kernel callable against an FP64 reference "
                "(non-contiguous strides, unaligned offsets, prime shapes, numeric extremes, and optional CUDA Graph safety)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target callable 'pkg.mod:fn' or 'file.py:fn'"},
                    "reference": {"type": "string", "description": "FP64 reference callable 'pkg.mod:fn'"},
                    "dtype": {"type": "string", "enum": ["fp32", "fp16", "bf16", "int8"], "default": "fp16"},
                    "device": kernel_device,
                    "rel_l2": {"type": "number", "default": 0.01},
                    "min_sqnr_db": {"type": "number", "default": 30.0},
                    "include_extremes": {"type": "boolean", "default": True},
                    "check_graph": {"type": "boolean", "default": True},
                },
                "required": ["target", "reference"],
            },
        },
        {
            "name": "bench_kernel",
            "description": (
                "Run an anti-noise GPU microbenchmark with mandatory L2 cache flush (> device L2), "
                "optional interleaved A-B-A-B comparison, CUDA Graph launch-overhead split, bootstrap CI, "
                "and NVML clock/temperature sampling."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target callable 'pkg.mod:fn' or 'file.py:fn'"},
                    "baseline": {"type": "string", "description": "Optional baseline callable for A-B-A-B comparison"},
                    "shape": {"type": "array", "items": {"type": "integer", "minimum": 1}, "default": [129, 71]},
                    "dtype": {"type": "string", "enum": ["fp32", "fp16", "bf16"], "default": "fp16"},
                    "device": kernel_device,
                    "warmup_iters": {"type": "integer", "minimum": 0, "default": 10},
                    "measured_iters": {"type": "integer", "minimum": 1, "default": 30},
                    "l2_flush": {"type": "boolean", "default": True},
                    "graph_split": {"type": "boolean", "default": True},
                },
                "required": ["target"],
            },
        },
        {
            "name": "validate_report",
            "description": "Validate a JSON benchmark/audit report object or file path against bench_report.v1.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "report": {"type": "object", "description": "Inline report object to validate"},
                    "path": {"type": "string", "description": "Path to a JSON report file to validate"},
                },
            },
        },
        {
            "name": "compare_reports",
            "description": (
                "Compare two bench_report.v1.json reports (inline objects or file paths) across matching "
                "benchmark IDs using bootstrap CI overlap and Mann-Whitney U / IQR significance testing."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "base_report": {"type": "object", "description": "Inline baseline report object"},
                    "target_report": {"type": "object", "description": "Inline target report object"},
                    "base_path": {"type": "string", "description": "Path to baseline bench_report.v1.json"},
                    "target_path": {"type": "string", "description": "Path to target bench_report.v1.json"},
                    "threshold_pct": {"type": "number", "default": 5.0},
                    "alpha": {"type": "number", "default": 0.05},
                },
            },
        },
        {
            "name": "engine_diff",
            "description": "Compare two layer traces or audit exact token parity between fused and unfused fusionrt runs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"enum": ["trace-diff", "fused-vs-unfused"], "default": "trace-diff"},
                    "trace_a": {"type": ["object", "string"], "description": "Reference trace object or JSON path"},
                    "trace_b": {"type": ["object", "string"], "description": "Candidate trace object or JSON path"},
                    "fusionrt": {"type": "string", "description": "Path to the fusionrt executable"},
                    "model": {"type": "string", "description": "Path to the GGUF model"},
                    "prompt": {"type": "string"},
                    "steps": {"type": "integer", "minimum": 1, "default": 16},
                },
            },
        },
        {
            "name": "roofline_attribution",
            "description": "Rank fusionrt operators by time and estimate gains using measured inferpeak ceilings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hw_profile": {"type": ["object", "string"], "description": "inferpeak profile or benchmark report object or JSON path"},
                    "ops_trace": {"type": ["object", "string"], "description": "fusionrt per-op trace object or JSON path"},
                    "backend": {"enum": ["cuda", "vulkan", "cpu"], "description": "Backend of a legacy trace"},
                    "device_index": {"type": "integer", "minimum": 0, "description": "Device ordinal of a legacy trace"},
                    "device_uuid": {"type": "string", "description": "Device UUID of a legacy trace"},
                },
                "required": ["hw_profile", "ops_trace"],
            },
        },
        {
            "name": "run_selftest",
            "description": "Run the fault-injection self-test suite across CUDA, PyTorch, Triton, and Vulkan.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_triton": {"type": "boolean", "default": True},
                    "include_vulkan": {"type": "boolean", "default": True},
                },
            },
        },
    ]


def _respond(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _dtype_from_str(name: str) -> torch.dtype:
    table = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16, "int8": torch.int8}
    if name not in table:
        raise ValueError(f"Unsupported dtype {name!r}")
    return table[name]


def _handle_tool_call(
    name: str, args: dict[str, Any], device: torch.device | None = None,
) -> tuple[str, dict[str, Any]]:
    if name == "engine_diff":
        mode = args.get("mode", "trace-diff")
        if mode not in ("trace-diff", "fused-vs-unfused"):
            raise ValueError("mode must be trace-diff or fused-vs-unfused")
        result = run_engine_diff(
            mode=mode, trace_a=args.get("trace_a"), trace_b=args.get("trace_b"), fusionrt=args.get("fusionrt"),
            model=args.get("model"), prompt=args.get("prompt"), steps=args.get("steps", 16),
        )
        return format_engine_diff_markdown(result), result

    if name == "roofline_attribution":
        profile, trace = args["hw_profile"], args["ops_trace"]
        result = attribute_ops_roofline(
            profile if isinstance(profile, dict) else read_json_object(profile),
            trace if isinstance(trace, dict) else read_json_object(trace),
            backend=args.get("backend"), device_index=args.get("device_index"), uuid=args.get("device_uuid"),
        )
        return format_roofline_markdown(result), result

    if name == "probe_hardware":
        dev = int(args.get("device", 0))
        hw = collect_hardware_info(dev)
        gpu = hw["devices"][0]["name"] if hw["devices"] else "none"
        summary = f"Device 0: {gpu} | NVML available={hw['nvml_telemetry'].get('available')} | schema={SCHEMA_PATH.name}"
        return summary, hw

    if name == "validate_report":
        if "report" in args and isinstance(args["report"], dict):
            payload = args["report"]
        elif "path" in args and isinstance(args["path"], str):
            payload = json.loads(Path(args["path"]).read_text(encoding="utf-8"))
        else:
            raise ValueError("Provide either 'report' (object) or 'path' (string)")
        errors = validate_report(payload)
        result = {"valid": len(errors) == 0, "errors": errors}
        summary = "VALID against bench_report.v1.json" if not errors else f"INVALID: {len(errors)} error(s)"
        return summary, result

    if name == "compare_reports":
        if isinstance(args.get("base_report"), dict):
            base_payload = args["base_report"]
        elif isinstance(args.get("base_path"), str):
            base_payload = json.loads(Path(args["base_path"]).read_text(encoding="utf-8"))
        else:
            raise ValueError("Provide either 'base_report' (object) or 'base_path' (string)")

        if isinstance(args.get("target_report"), dict):
            target_payload = args["target_report"]
        elif isinstance(args.get("target_path"), str):
            target_payload = json.loads(Path(args["target_path"]).read_text(encoding="utf-8"))
        else:
            raise ValueError("Provide either 'target_report' (object) or 'target_path' (string)")

        res = compare_reports(
            base_payload,
            target_payload,
            regression_threshold_pct=float(args.get("threshold_pct", 5.0)),
            alpha=float(args.get("alpha", 0.05)),
        )
        return format_compare_markdown(res), res

    if name == "run_selftest":
        res = run_fault_injection_suite(
            include_triton=bool(args.get("include_triton", True)),
            include_vulkan=bool(args.get("include_vulkan", True)),
        )
        summary = f"selftest: {res['passed']}/{res['total']} passed (all_passed={res['all_passed']})"
        return summary, res

    if name == "audit_kernel":
        target_spec = str(args["target"])
        ref_spec = str(args["reference"])
        dtype_str = str(args.get("dtype", "fp16"))
        assert device is not None
        dev = device.index or 0
        use_cuda = device.type == "cuda"
        check_graph = bool(args.get("check_graph", True))
        target_fn = load_callable(target_spec)
        ref_fn = load_callable(ref_spec)
        thresholds = AuditThresholds(
            rel_l2=float(args.get("rel_l2", 0.01)),
            min_sqnr_db=float(args.get("min_sqnr_db", 30.0)),
        )
        cases = generate_adversarial_suite(
            target_dtype=_dtype_from_str(dtype_str),
            device=device,
            include_extremes=bool(args.get("include_extremes", True)),
        )
        entries = []
        for c in cases:
            try:
                ro = ref_fn(*c.inputs_fp64)
                to = target_fn(*c.inputs_target)
                aud = audit_tensors(to, ro.to(torch.float64), thresholds=thresholds)
                status = "pass" if aud["passed"] else "fail"
                notes = c.notes
            except Exception as exc:
                aud = None
                status = "fail"
                notes = f"{c.notes} | {type(exc).__name__}: {exc}"
            entry: dict[str, Any] = {
                "id": c.name,
                "suite": "adversarial_audit",
                "name": f"{target_spec}:{c.name}",
                "backend": "pytorch" if use_cuda else "cpu",
                "device_index": dev,
                "dtype": dtype_str,
                "shape": list(c.inputs_target[0].shape),
                "status": status,
                "notes": notes,
            }
            if aud is not None:
                entry["numerical_audit"] = aud
            entries.append(entry)

        if check_graph and use_cuda:
            sample_in = cases[0].inputs_target
            g_res = check_cuda_graph_safety(target_fn, sample_in)
            entries.append(
                {
                    "id": "cuda_graph_safety",
                    "suite": "adversarial_audit",
                    "name": f"{target_spec}:cuda_graph_safety",
                    "backend": "cuda",
                    "device_index": dev,
                    "dtype": dtype_str,
                    "shape": list(sample_in[0].shape),
                    "status": "pass" if g_res.safe else "fail",
                    "notes": g_res.error or "CUDA Graph capture/replay ok",
                }
            )
        passed = sum(1 for e in entries if e["status"] == "pass")
        hw = collect_hardware_info(device.index)
        report = {
            "schema_version": "bench_report.v1",
            "generated_at": utc_now_iso(),
            "tool": {"name": "kernprobe", "version": __version__, "command": "mcp:audit_kernel"},
            "hardware": hw,
            "methodology": {
                "l2_flush": {"enabled": False, "buffer_bytes": 0},
                "interleaved_ab": {"enabled": False},
                "timer_backend": "cuda_event" if use_cuda else "cpu_chrono",
                **device_metadata(
                    args.get("device", "auto"), device, cuda_graph_safety=check_graph,
                    nvml_telemetry=hw["nvml_telemetry"]["available"] or "NVML telemetry unavailable",
                ),
            },
            "benchmarks": entries,
            "summary": {
                "total_cases": len(entries),
                "passed": passed,
                "failed": len(entries) - passed,
                "skipped": 0,
                "overall_status": "pass" if passed == len(entries) else "fail",
            },
        }
        summary = f"audit_kernel {target_spec}: {passed}/{len(entries)} passed"
        return summary, report

    if name == "bench_kernel":
        target_spec = str(args["target"])
        baseline_spec = args.get("baseline")
        shape = [int(x) for x in args.get("shape", [129, 71])]
        dtype_str = str(args.get("dtype", "fp16"))
        assert device is not None
        dev = device.index or 0
        inp = torch.randn(*shape, dtype=_dtype_from_str(dtype_str), device=device)
        fn_a = load_callable(target_spec)
        cfg = BenchConfig(
            warmup_iters=int(args.get("warmup_iters", 10)),
            measured_iters=int(args.get("measured_iters", 30)),
            l2_flush=bool(args.get("l2_flush", True)),
            device_index=dev,
            measure_graph_split=bool(args.get("graph_split", True)),
            use_cuda=device.type == "cuda",
        )
        entries = []
        if baseline_spec:
            fn_b = load_callable(str(baseline_spec))
            ab = benchmark_interleaved_ab(lambda: fn_a(inp), lambda: fn_b(inp), config=cfg)
            methodology = ab["methodology"]
            entries.append(
                {
                    "id": "target",
                    "suite": "microbenchmark",
                    "name": target_spec,
                    "backend": "pytorch" if cfg.use_cuda else "cpu",
                    "device_index": dev,
                    "dtype": dtype_str,
                    "shape": shape,
                    "timing": ab["timing_a"],
                    "status": "pass",
                }
            )
            entries.append(
                {
                    "id": "baseline",
                    "suite": "microbenchmark",
                    "name": str(baseline_spec),
                    "backend": "pytorch" if cfg.use_cuda else "cpu",
                    "device_index": dev,
                    "dtype": dtype_str,
                    "shape": shape,
                    "timing": ab["timing_b"],
                    "status": "pass",
                }
            )
            summary = f"bench_kernel A={ab['timing_a']['median']}us B={ab['timing_b']['median']}us"
        else:
            stats, methodology = benchmark_single(lambda: fn_a(inp), config=cfg)
            entries.append(
                {
                    "id": "target",
                    "suite": "microbenchmark",
                    "name": target_spec,
                    "backend": "pytorch" if cfg.use_cuda else "cpu",
                    "device_index": dev,
                    "dtype": dtype_str,
                    "shape": shape,
                    "timing": stats,
                    "status": "pass",
                }
            )
            summary = f"bench_kernel {target_spec}: median={stats['median']}us iqr={stats['iqr']}us"

        hw = collect_hardware_info(device.index)
        methodology.update(device_metadata(
            args.get("device", "auto"), device, l2_flush=cfg.l2_flush,
            cuda_graph_split=graph_split_status(cfg.measure_graph_split, entries),
            nvml_telemetry=hw["nvml_telemetry"]["available"] or "NVML telemetry unavailable",
        ))
        report = {
            "schema_version": "bench_report.v1",
            "generated_at": utc_now_iso(),
            "tool": {"name": "kernprobe", "version": __version__, "command": "mcp:bench_kernel"},
            "hardware": hw,
            "methodology": methodology,
            "benchmarks": entries,
            "summary": {
                "total_cases": len(entries),
                "passed": len(entries),
                "failed": 0,
                "skipped": 0,
                "overall_status": "pass",
            },
        }
        return summary, report

    raise KeyError(f"Unknown tool {name!r}")


def handle_jsonrpc_message(
    raw_line: str, *, seen_ids: set[str | int] | None = None,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Process one JSON-RPC line, including a batch. Reuse seen_ids across a session."""
    try:
        req = loads_strict_json(raw_line)
    except (ValueError, RecursionError) as exc:
        return _rpc_err(None, -32700, str(exc))
    if seen_ids is None:
        seen_ids = set()
    if isinstance(req, list):
        if not req:
            return _rpc_err(None, -32600, "Invalid Request")
        responses = [response for item in req if (response := _handle_request(item, seen_ids)) is not None]
        return responses or None
    return _handle_request(req, seen_ids)


def _handle_request(req: Any, seen_ids: set[str | int]) -> dict[str, Any] | None:
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
        return _rpc_err(None, -32600, "Invalid Request")
    if "id" not in req:
        return None
    req_id = req.get("id")
    if type(req_id) not in (str, int):
        return _rpc_err(None, -32600, "MCP request IDs must be strings or integers")
    if req_id in seen_ids:
        return _rpc_err(req_id, -32600, "MCP request ID has already been used")
    seen_ids.add(req_id)
    method = req["method"]
    if method == "initialized" or method.startswith("notifications/"):
        return _rpc_err(req_id, -32600, f"{method} is a notification and must omit id")
    params = req.get("params", {})
    if not isinstance(params, dict):
        return _rpc_err(req_id, -32602, "params must be an object")
    if "_meta" in params and not isinstance(params["_meta"], dict):
        return _rpc_err(req_id, -32602, "params._meta must be an object")

    if method == "initialize":
        client = params.get("clientInfo")
        if not (
            isinstance(params.get("protocolVersion"), str) and isinstance(params.get("capabilities"), dict)
            and isinstance(client, dict) and all(isinstance(client.get(field), str) for field in ("name", "version"))
        ):
            return _rpc_err(req_id, -32602, "initialize requires protocolVersion, capabilities and clientInfo")
        return _respond(
            req_id,
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kernprobe", "version": __version__},
            },
        )
    if method == "ping":
        return _respond(req_id, {})
    if method == "tools/list":
        if "cursor" in params:
            return _rpc_err(req_id, -32602, "Invalid tools/list cursor")
        return _respond(req_id, {"tools": list_tools()})
    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _rpc_err(req_id, -32602, "params.name must be a nonempty string")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _rpc_err(req_id, -32602, "params.arguments must be an object")
        try:
            if tool_name in ("audit_kernel", "bench_kernel"):
                device = resolve_device(arguments.get("device", "auto"))
                with device_context(device):
                    summary, payload = _handle_tool_call(tool_name, arguments, device)
            else:
                summary, payload = _handle_tool_call(tool_name, arguments)
            return _respond(
                req_id,
                {
                    "content": [
                        {"type": "text", "text": summary},
                        {"type": "text", "text": json.dumps(payload, indent=2, allow_nan=False)},
                    ]
                },
            )
        except DeviceSelectionError as exc:
            response = _rpc_err(req_id, -32602, str(exc))
            response["error"]["data"] = exc.details
            return response
        except KeyError as exc:
            return _rpc_err(req_id, -32602, str(exc))
        except Exception as exc:
            return _rpc_err(req_id, -32602, f"{type(exc).__name__}: {exc}")

    return _rpc_err(req_id, -32601, f"method not found: {method}")


def run_mcp_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Serve MCP over newline-delimited stdio JSON-RPC 2.0."""
    inp = stdin or sys.stdin
    out = stdout or sys.stdout
    seen_ids: set[str | int] = set()
    for line in inp:
        stripped = line.strip()
        if not stripped:
            continue
        resp = handle_jsonrpc_message(stripped, seen_ids=seen_ids)
        if resp is not None:
            out.write(json.dumps(resp, allow_nan=False) + "\n")
            out.flush()
    return 0
