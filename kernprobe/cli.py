"""Command-line interface for kernprobe."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from kernprobe import __version__
from kernprobe.adversarial import (
    CanaryGuard,
    check_cuda_graph_safety,
    generate_adversarial_suite,
)
from kernprobe.auditor import (
    AuditThresholds,
    audit_tensors,
    emit_repro_script,
    shrink_failing_inputs,
)
from kernprobe.compare import compare_reports, format_compare_markdown
from kernprobe.device import DeviceSelectionError, device_context, device_metadata, graph_split_status, resolve_device
from kernprobe.engine_audit import (
    AUDIT_KV_TYPES,
    ENGINE_DIFF_MODES,
    format_engine_diff_markdown,
    format_longctx_audit_markdown,
    run_engine_diff,
    run_longctx_audit,
)
from kernprobe.mcp import run_mcp_stdio
from kernprobe.operator_cli import add_operator_parser
from kernprobe.quality import evaluate_quality, format_quality_markdown
from kernprobe.receipt import diff_receipts, format_token_divergence, make_receipt
from kernprobe.roofline import (
    attribute_ops_roofline,
    diff_ops_roofline,
    format_roofline_diff_markdown,
    format_roofline_markdown,
)
from kernprobe.runners import find_companion_executable, load_callable
from kernprobe.schema import SCHEMA_PATH, read_json_object, utc_now_iso, validate_report
from kernprobe.selftest.suite import run_fault_injection_suite
from kernprobe.suite import run_suite_stages
from kernprobe.telemetry import collect_hardware_info
from kernprobe.timing import BenchConfig, benchmark_interleaved_ab, benchmark_single
from kernprobe.webui import build_ui_config, run_webui


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "fp64": torch.float64,
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "int8": torch.int8,
    }
    if hasattr(torch, "float8_e4m3fn"):
        table["fp8"] = torch.float8_e4m3fn
        table["fp8_e4m3fn"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        table["fp8_e5m2"] = torch.float8_e5m2
    key = name.lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(table)}")
    return table[key]


def _make_sample_inputs(shape: list[int], dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    t = torch.randn(*shape, dtype=torch.float32, device=device)
    if dtype == torch.int8:
        t = (t * 16.0).round().clamp(-127, 127).to(torch.int8)
    elif dtype != torch.float32:
        t = t.to(dtype)
    return (t,)


def _cmd_info(args: argparse.Namespace) -> int:
    hw = collect_hardware_info(device_index=args.device)
    payload = {
        "tool": {"name": "kernprobe", "version": __version__},
        "schema_path": str(SCHEMA_PATH),
        "hardware": hw,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    try:
        errors = validate_report(read_json_object(report_path), schema_path=args.schema)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"VALID: {report_path} matches {args.schema or SCHEMA_PATH.name}")
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    res = run_fault_injection_suite(
        include_triton=not args.no_triton,
        include_vulkan=not args.no_vulkan,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for r in res["results"]:
            tag = "PASS" if r["passed"] else "FAIL"
            print(f"[{tag}] {r['id']} ({r['fault_class']}, {r['backend']}) -> {r['details']}")
        print(f"Summary: {res['passed']}/{res['total']} passed")
    return 0 if res["all_passed"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    device = args.resolved_device
    device_index = device.index or 0
    dtype = _parse_dtype(args.dtype)
    shape = [int(x) for x in args.shape.split("x")]
    inputs = _make_sample_inputs(shape, dtype, device)

    fn_a = load_callable(args.target)
    cfg = BenchConfig(
        warmup_iters=args.warmup,
        measured_iters=args.iters,
        l2_flush=not args.no_l2_flush,
        device_index=device_index,
        measure_graph_split=not args.no_graph_split,
        use_cuda=device.type == "cuda",
    )
    hw = collect_hardware_info(device.index)
    entries: list[dict[str, Any]] = []

    if args.baseline:
        fn_b = load_callable(args.baseline)
        ab = benchmark_interleaved_ab(lambda: fn_a(*inputs), lambda: fn_b(*inputs), config=cfg)
        methodology = ab["methodology"]
        entries.append(
            {
                "id": "target",
                "suite": "microbenchmark",
                "name": args.target,
                "backend": "pytorch" if cfg.use_cuda else "cpu",
                "device_index": device_index,
                "dtype": args.dtype,
                "shape": shape,
                "timing": ab["timing_a"],
                "metrics": {"speedup_vs_baseline": round(1.0 / max(ab["speedup_b_over_a"], 1e-9), 6), "baseline_id": "baseline"},
                "status": "pass",
            }
        )
        entries.append(
            {
                "id": "baseline",
                "suite": "microbenchmark",
                "name": args.baseline,
                "backend": "pytorch" if cfg.use_cuda else "cpu",
                "device_index": device_index,
                "dtype": args.dtype,
                "shape": shape,
                "timing": ab["timing_b"],
                "status": "pass",
            }
        )
    else:
        stats, methodology = benchmark_single(lambda: fn_a(*inputs), config=cfg)
        entries.append(
            {
                "id": "target",
                "suite": "microbenchmark",
                "name": args.target,
                "backend": "pytorch" if cfg.use_cuda else "cpu",
                "device_index": device_index,
                "dtype": args.dtype,
                "shape": shape,
                "timing": stats,
                "status": "pass",
            }
        )

    methodology.update(device_metadata(
        args.device, device, l2_flush=cfg.l2_flush, cuda_graph_split=graph_split_status(cfg.measure_graph_split, entries),
        nvml_telemetry=hw["nvml_telemetry"]["available"] or "NVML telemetry unavailable",
    ))
    report = {
        "schema_version": "bench_report.v1",
        "generated_at": utc_now_iso(),
        "tool": {"name": "kernprobe", "version": __version__, "command": "kernprobe bench"},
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
    errs = validate_report(report)
    if errs:
        raise RuntimeError(f"Generated invalid report: {errs}")
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    device = args.resolved_device
    device_index = device.index or 0
    use_cuda = device.type == "cuda"
    dtype = _parse_dtype(args.dtype)
    target_fn = load_callable(args.target)
    ref_fn = load_callable(args.reference)
    thresholds = AuditThresholds(rel_l2=args.rel_l2, min_sqnr_db=args.min_sqnr)

    cases = generate_adversarial_suite(target_dtype=dtype, device=device, include_extremes=not args.no_extremes)
    hw = collect_hardware_info(device.index)
    entries: list[dict[str, Any]] = []

    for c in cases:
        try:
            ref_out = ref_fn(*c.inputs_fp64)
            tgt_out = target_fn(*c.inputs_target)
            if isinstance(ref_out, tuple):
                ref_out = ref_out[0]
            if isinstance(tgt_out, tuple):
                tgt_out = tgt_out[0]
            if use_cuda:
                torch.cuda.synchronize()
            aud = audit_tensors(tgt_out, ref_out.to(torch.float64), thresholds=thresholds)
            if not aud["passed"] and args.shrink_dir:
                def reference_slices(cands: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
                    return [
                        inp64[tuple(slice(0, s) for s in cand.shape)]
                        for inp64, cand in zip(c.inputs_fp64, cands)
                    ]

                def _fails(cands: tuple[torch.Tensor, ...]) -> bool:
                    ro = ref_fn(*reference_slices(cands))
                    to = target_fn(*cands)
                    if isinstance(ro, tuple):
                        ro = ro[0]
                    if isinstance(to, tuple):
                        to = to[0]
                    return not audit_tensors(to, ro.to(torch.float64), thresholds=thresholds)["passed"]

                shrunk = shrink_failing_inputs(_fails, c.inputs_target)
                repro_txt = emit_repro_script(
                    c.name, shrunk, args.target, args.reference, aud, reference_inputs=reference_slices(shrunk),
                )
                repro_dir = Path(args.shrink_dir)
                repro_dir.mkdir(parents=True, exist_ok=True)
                repro_file = repro_dir / f"repro_{c.name}.py"
                repro_file.write_text(repro_txt, encoding="utf-8")
                aud["repro_script"] = repro_file.name
            status = "pass" if aud["passed"] else "fail"
            notes = c.notes
        except Exception as exc:
            aud = {
                "reference_dtype": "fp64",
                "target_dtype": args.dtype,
                "num_elements": int(c.inputs_target[0].numel()),
                "passed": False,
                "max_abs": None,
                "rel_l2": None,
                "cosine_similarity": None,
                "sqnr_db": None,
                "ulp": {"p50": None, "p99": None, "max": None},
                "max_error_coords": [],
                "oob_detected": False,
            }
            status = "fail"
            notes = f"{c.notes} | exception: {type(exc).__name__}: {exc}"

        entries.append(
            {
                "id": c.name,
                "suite": "adversarial_audit",
                "name": f"{args.target}:{c.name}",
                "backend": "pytorch" if use_cuda else "cpu",
                "device_index": device_index,
                "dtype": args.dtype,
                "shape": list(c.inputs_target[0].shape),
                "numerical_audit": aud,
                "status": status,
                "notes": notes,
            }
        )

    if args.check_graph and use_cuda:
        sample_in = cases[0].inputs_target
        g_res = check_cuda_graph_safety(target_fn, sample_in)
        entries.append(
            {
                "id": "cuda_graph_safety",
                "suite": "adversarial_audit",
                "name": f"{args.target}:cuda_graph_safety",
                "backend": "cuda",
                "device_index": device_index,
                "dtype": args.dtype,
                "shape": list(sample_in[0].shape),
                "status": "pass" if g_res.safe else "fail",
                "notes": g_res.error or "CUDA Graph capture and replay matched eager",
            }
        )

    passed_cnt = sum(1 for e in entries if e["status"] == "pass")
    failed_cnt = len(entries) - passed_cnt
    report = {
        "schema_version": "bench_report.v1",
        "generated_at": utc_now_iso(),
        "tool": {"name": "kernprobe", "version": __version__, "command": "kernprobe audit"},
        "hardware": hw,
        "methodology": {
            "l2_flush": {"enabled": False, "buffer_bytes": 0},
            "interleaved_ab": {"enabled": False},
            "timer_backend": "cuda_event" if use_cuda else "cpu_chrono",
            **device_metadata(
                args.device, device, cuda_graph_safety=args.check_graph,
                nvml_telemetry=hw["nvml_telemetry"]["available"] or "NVML telemetry unavailable",
            ),
        },
        "benchmarks": entries,
        "summary": {
            "total_cases": len(entries),
            "passed": passed_cnt,
            "failed": failed_cnt,
            "skipped": 0,
            "overall_status": "pass" if failed_cnt == 0 else "fail",
        },
    }
    errs = validate_report(report)
    if errs:
        raise RuntimeError(f"Generated invalid report: {errs}")
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if failed_cnt == 0 else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        base_data = read_json_object(args.base)
        target_data = read_json_object(args.target)
        res = compare_reports(
            base_data,
            target_data,
            regression_threshold_pct=args.threshold,
            alpha=args.alpha,
            strict_contract=args.fail_on_regression,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    fmt = args.format
    if fmt == "auto":
        if args.out and Path(args.out).suffix.lower() == ".json":
            fmt = "json"
        else:
            fmt = "md"

    rendered = json.dumps(res, indent=2) + "\n" if fmt == "json" else format_compare_markdown(res)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if args.fail_on_regression:
        summary = res["summary"]
        if not summary["comparable_count"]:
            print("ERROR: No comparable benchmarks between baseline and target", file=sys.stderr)
        if summary["missing_expected_count"] and not args.allow_partial:
            print("ERROR: Target is missing baseline benchmarks: " +
                  ", ".join(res["missing_expected_ids"]), file=sys.stderr)
        if res["incomparable_ids"]:
            print("ERROR: Incomparable benchmark contracts: " + ", ".join(res["incomparable_ids"]), file=sys.stderr)
        if summary["has_regression"] or summary["incomparable_count"] or not summary["comparable_count"] or (
            summary["missing_expected_count"] and not args.allow_partial
        ):
            return 1
    return 0


def _write_workbench_report(result: dict, markdown: str, args: argparse.Namespace) -> None:
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    if not args.out and not args.md:
        print(markdown, end="")


def _cmd_engine_diff(args: argparse.Namespace) -> int:
    threshold = args.fail_on_regression
    try:
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0 or args.mode == "trace-diff"):
            raise ValueError("--fail-on-regression requires a nonnegative percentage and an engine run")
        result = run_engine_diff(
            mode=args.mode, fusionrt=args.fusionrt, llama=args.llama, model=args.model, prompt=args.prompt,
            steps=args.steps, trace_a=args.trace_a, trace_b=args.trace_b,
            kv_type=args.kv_type, max_seq=args.max_seq, profile=args.profile, fa=args.fa,
            spec_mtp=args.spec_mtp, slots=args.slots,
        )
        _write_workbench_report(result, format_engine_diff_markdown(result), args)
        deltas = [result.get(key) for key in ("prefill_delta_pct", "decode_delta_pct")]
        if threshold is not None and all(delta is None for delta in deltas):
            raise ValueError("No comparable throughput measurements for --fail-on-regression")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    mismatch = args.fail_on_mismatch and not result.get("matched", result.get("exact_match"))
    regression = threshold is not None and any(delta is not None and delta < -threshold for delta in deltas)
    return int(mismatch or regression)


def _read_run(path: str, key: str | None) -> dict:
    data = read_json_object(path)
    if key is None:
        return data
    run = data.get(key)
    if not isinstance(run, dict):
        raise ValueError(f"{path} has no run object named {key!r}")
    return run


def _cmd_receipt(args: argparse.Namespace) -> int:
    try:
        receipt = make_receipt(args.model, _read_run(args.run, args.run_key), read_json_object(args.metadata))
        payload = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        if args.out:
            Path(args.out).write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_receipt_diff(args: argparse.Namespace) -> int:
    try:
        result = diff_receipts(
            _read_run(args.base, args.base_run_key), _read_run(args.target, args.target_run_key), context=args.context,
        )
        first = result["first_token_divergence"]
        report = "# Receipt diff\n\n" + (format_token_divergence(first) if first else "Token IDs match.\n")
        if changes := result["metadata_differences"]:
            report += "\nChanged metadata fields: " + ", ".join(changes) + "\n"
        _write_workbench_report(result, report, args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return int(args.fail_on_mismatch and not result["tokens_match"])


def _cmd_quality_diff(args: argparse.Namespace) -> int:
    try:
        limit = args.max_kld
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            raise ValueError("--max-kld must be finite and nonnegative")
        result = evaluate_quality(
            read_json_object(args.base), read_json_object(args.target), near_tie_margin=args.near_tie_margin,
        )
        _write_workbench_report(result, format_quality_markdown(result), args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return int(limit is not None and any(row["max_kld"] > limit for row in result["buckets"].values()))


def _cmd_roofline(args: argparse.Namespace) -> int:
    try:
        result = attribute_ops_roofline(
            read_json_object(args.profile), read_json_object(args.trace),
            backend=args.backend, device_index=args.device_index, uuid=args.device_uuid,
        )
        _write_workbench_report(result, format_roofline_markdown(result), args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_roofline_diff(args: argparse.Namespace) -> int:
    try:
        result = diff_ops_roofline(
            read_json_object(args.profile), read_json_object(args.base), read_json_object(args.target),
            backend=args.backend, device_index=args.device_index, uuid=args.device_uuid,
        )
        _write_workbench_report(result, format_roofline_diff_markdown(result), args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_longctx_audit(args: argparse.Namespace) -> int:
    try:
        result = run_longctx_audit(
            fusionrt=args.fusionrt, model=args.model, lengths=tuple(map(int, args.lengths.split(","))),
            kv_types=tuple(dtype.strip() for dtype in args.kv_types.split(",")),
            max_seq=args.max_seq, profile=args.profile, seed=args.seed, passkey=args.passkey, steps=args.steps,
            needle_depths=tuple(float(depth) for group in (args.needle_depth or ["0.5"]) for depth in group.split(",")),
            spec_mtp=args.spec_mtp, slots=args.slots,
        )
        _write_workbench_report(result, format_longctx_audit_markdown(result), args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return int(not result["passed"])


def _resolve_companion_exe(explicit: str | None, bin_name: str) -> Path | None:
    return find_companion_executable(bin_name, explicit)


def _cmd_suite(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    inferpeak_exe = _resolve_companion_exe(args.inferpeak, "inferpeak")
    fusionrt_exe = _resolve_companion_exe(args.fusionrt, "fusionrt")
    result, errors = run_suite_stages(
        out_dir, inferpeak_exe, fusionrt_exe, quick=args.quick, include_selftest=not args.skip_selftest,
        include_triton=not args.no_triton, include_vulkan=not args.no_vulkan, device_index=args.device,
    )

    hw = collect_hardware_info(device_index=args.device if result.get("device") else (0 if args.device is None else None))
    dev0 = (hw.get("devices") or [{}])[0]
    dev_name = result.get("device", {}).get("device_name", dev0.get("name", "CPU"))
    dev_drv = dev0.get("driver_version") or hw.get("nvml_telemetry", {}).get("driver_version") or "n/a"
    lines = [
        "# GPU Toolchain Suite Summary", "",
        f"- Generated: `{utc_now_iso()}`",
        f"- Device: `{dev_name}` | Driver `{dev_drv}`", "",
        "## Stage Results", "",
    ]
    if "selftest" in result:
        st = result["selftest"]
        lines.append(f"- `kernprobe selftest`: {st['passed']}/{st['total']} passed")
    if "inferpeak_cases" in result:
        lines.append(f"- `inferpeak`: {result['inferpeak_cases']} valid cases → `inferpeak.json`, `inferpeak.html`")
        lines.append(f"- Device profile: {'`device_profile.json`' if result['profile_ready'] else 'unavailable'}")
    elif args.inferpeak and inferpeak_exe is None:
        errors.append(f"inferpeak executable not found: {args.inferpeak}")
    elif inferpeak_exe is None:
        lines.append("- `inferpeak`: skipped (executable not found)")
    if "fusionrt_cases" in result:
        lines.append(f"- `fusionrt bench`: {result['fusionrt_cases']} valid cases → `fusionrt_bench.json`")
        if "ops_trace" in result:
            trace = result["ops_trace"]
            lines.append(f"- `fusionrt run`: `{trace}`" if trace else "- `fusionrt run`: skipped (no GGUF found)")
    elif args.fusionrt and fusionrt_exe is None:
        errors.append(f"fusionrt executable not found: {args.fusionrt}")
    elif fusionrt_exe is None:
        lines.append("- `fusionrt`: skipped (executable not found)")

    lines.extend(["", f"**{'FAIL' if errors else 'PASS'}** ({result['valid_cases']} valid cases)"])
    lines.extend(f"- {error}" for error in errors)
    summary_path = out_dir / "suite_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote unified suite summary: {summary_path}")
    return int(bool(errors))


def _positive_iters(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("--iters must be at least 1")
    return count


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kernprobe", description="Cross-API GPU kernel differential auditor & microbenchmark platform")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print GPU/CPU hardware and NVML telemetry")
    p_info.add_argument("--device", type=int, default=0)
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate", help="Validate a JSON report against bench_report.v1.json")
    p_val.add_argument("report", help="Path to JSON report")
    p_val.add_argument("--schema", default=None, help="Optional custom schema path")
    p_val.set_defaults(func=_cmd_validate)

    p_self = sub.add_parser("selftest", help="Run fault-injection self-tests on real GPU hardware")
    p_self.add_argument("--json", action="store_true")
    p_self.add_argument("--no-triton", action="store_true")
    p_self.add_argument("--no-vulkan", action="store_true")
    p_self.set_defaults(func=_cmd_selftest)

    p_bench = sub.add_parser("bench", help="Run anti-noise microbenchmark with L2 flush and Graph split")
    p_bench.add_argument("--target", required=True, help="Callable spec 'pkg.mod:fn' or 'file.py:fn'")
    p_bench.add_argument("--baseline", default=None, help="Optional baseline callable for interleaved A-B-A-B")
    p_bench.add_argument("--shape", default="129x71", help="Input tensor shape, e.g. 129x71")
    p_bench.add_argument("--dtype", default="fp16")
    p_bench.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or CUDA index (default: auto)")
    p_bench.add_argument("--warmup", type=int, default=10)
    p_bench.add_argument("--iters", type=_positive_iters, default=50)
    p_bench.add_argument("--no-l2-flush", action="store_true")
    p_bench.add_argument("--no-graph-split", action="store_true")
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_aud = sub.add_parser("audit", help="Run adversarial differential audit against FP64 reference")
    p_aud.add_argument("--target", required=True, help="Target callable spec 'pkg.mod:fn' or 'file.py:fn'")
    p_aud.add_argument("--reference", required=True, help="FP64 reference callable spec")
    p_aud.add_argument("--dtype", default="fp16")
    p_aud.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or CUDA index (default: auto)")
    p_aud.add_argument("--rel-l2", type=float, default=1e-2)
    p_aud.add_argument("--min-sqnr", type=float, default=30.0)
    p_aud.add_argument("--no-extremes", action="store_true")
    p_aud.add_argument("--check-graph", action="store_true")
    p_aud.add_argument("--shrink-dir", default=None)
    p_aud.add_argument("--out", default=None)
    p_aud.set_defaults(func=_cmd_audit)

    add_operator_parser(sub.add_parser("verify-ops", help="Differential verification of packed linear and non-causal attention"))

    p_cmp = sub.add_parser("compare", help="Compare two bench_report.v1.json files statistically")
    p_cmp.add_argument("base", help="Baseline bench_report.v1.json path")
    p_cmp.add_argument("target", help="Candidate bench_report.v1.json path")
    p_cmp.add_argument("--out", default=None, help="Output .md or .json file path")
    p_cmp.add_argument("--format", choices=["auto", "md", "json"], default="auto")
    p_cmp.add_argument("--threshold", type=float, default=5.0, help="Regression/improvement percent threshold (default: 5.0)")
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Significance alpha level (default: 0.05)")
    p_cmp.add_argument("--fail-on-regression", action="store_true",
                       help="Fail on regression, missing baseline benchmarks, or no comparable results")
    p_cmp.add_argument("--allow-partial", action="store_true",
                       help="Allow missing baseline benchmarks when gating a nonempty comparison")
    p_cmp.set_defaults(func=_cmd_compare)

    p_engine = sub.add_parser("engine-diff", help="Compare inference engines or locate the first divergent layer")
    p_engine.add_argument("--mode", choices=ENGINE_DIFF_MODES, default="vs-llama")
    p_engine.add_argument("--fusionrt", help="Path to the fusionrt executable")
    p_engine.add_argument("--llama", help="Path to llama-completion (defaults to PATH)")
    p_engine.add_argument("--model", help="Path to the GGUF model")
    p_engine.add_argument("--prompt")
    p_engine.add_argument("--steps", type=int, default=16)
    p_engine.add_argument("--kv-type", choices=AUDIT_KV_TYPES)
    p_engine.add_argument("--max-seq", type=int, help="Context capacity in tokens for both engines")
    p_engine.add_argument("--profile", help="Hardware profile JSON for fusionrt")
    p_engine.add_argument("--fa", action="store_true", help="Enable flash attention in llama.cpp (also enabled for Q8_0 KV)")
    p_engine.add_argument("--spec-mtp", action="store_true", help="Enable native fusionrt MTP")
    p_engine.add_argument("--slots", type=int, help="Fusionrt CUDA session slots")
    p_engine.add_argument("--trace-a", help="Reference layer trace JSON")
    p_engine.add_argument("--trace-b", help="Candidate layer trace JSON")
    p_engine.add_argument("--out", help="Write the JSON summary to this path")
    p_engine.add_argument("--md", help="Write the Markdown report to this path")
    p_engine.add_argument("--fail-on-mismatch", action="store_true")
    p_engine.add_argument("--fail-on-regression", type=float, metavar="PCT", help="Fail on a throughput drop greater than PCT")
    p_engine.set_defaults(func=_cmd_engine_diff)

    p_receipt = sub.add_parser("receipt", help="Record model and generation provenance")
    p_receipt.add_argument("--model", required=True, help="Model file to hash with SHA-256")
    p_receipt.add_argument("--run", required=True, help="Run JSON containing prompt_ids and generated_ids")
    p_receipt.add_argument("--run-key", help="Select a run object from an engine-diff report")
    p_receipt.add_argument("--metadata", required=True, help="JSON with git_commit, build, device_uuid, template, sampling and seed")
    p_receipt.add_argument("--out", help="Write the receipt JSON to this path")
    p_receipt.set_defaults(func=_cmd_receipt)

    p_receipt_diff = sub.add_parser("receipt-diff", help="Locate the first divergent prompt or committed token")
    p_receipt_diff.add_argument("--base", required=True, help="Reference receipt or run JSON")
    p_receipt_diff.add_argument("--target", required=True, help="Candidate receipt or run JSON")
    p_receipt_diff.add_argument("--base-run-key", help="Select a base run object from an engine-diff report")
    p_receipt_diff.add_argument("--target-run-key", help="Select a target run object from an engine-diff report")
    p_receipt_diff.add_argument("--context", type=int, default=4, help="Tokens on each side of the mismatch")
    p_receipt_diff.add_argument("--out", help="Write the JSON summary to this path")
    p_receipt_diff.add_argument("--md", help="Write the Markdown report to this path")
    p_receipt_diff.add_argument("--fail-on-mismatch", action="store_true")
    p_receipt_diff.set_defaults(func=_cmd_receipt_diff)

    p_quality = sub.add_parser("quality-diff", help="Compare paired next-token logits on a shared token sequence")
    p_quality.add_argument("--base", required=True, help="Reference logit capture JSON")
    p_quality.add_argument("--target", required=True, help="Candidate logit capture JSON")
    p_quality.add_argument("--near-tie-margin", type=float, default=0.1, help="Top-2 logit gap counted as a near tie")
    p_quality.add_argument("--max-kld", type=float, help="Fail if any paired KLD exceeds this limit")
    p_quality.add_argument("--out", help="Write the JSON summary to this path")
    p_quality.add_argument("--md", help="Write the Markdown report to this path")
    p_quality.set_defaults(func=_cmd_quality_diff)

    p_roofline = sub.add_parser("roofline", help="Rank per-op GPU bottlenecks against measured hardware ceilings")
    p_roofline.add_argument("--profile", required=True, help="inferpeak device profile or benchmark report JSON")
    p_roofline.add_argument("--trace", required=True, help="fusionrt per-op trace JSON")
    p_roofline.add_argument("--out", help="Write the JSON summary to this path")
    p_roofline.add_argument("--md", help="Write the Markdown report to this path")
    p_roofline.set_defaults(func=_cmd_roofline)

    p_diff = sub.add_parser("roofline-diff", help="Compare per-op Roofline measurements across two traces")
    p_diff.add_argument("--profile", required=True, help="inferpeak device profile or benchmark report JSON")
    p_diff.add_argument("--base", required=True, help="Reference fusionrt per-op trace JSON")
    p_diff.add_argument("--target", required=True, help="Candidate fusionrt per-op trace JSON")
    p_diff.add_argument("--out", help="Write the JSON summary to this path")
    p_diff.add_argument("--md", help="Write the Markdown report to this path")
    p_diff.set_defaults(func=_cmd_roofline_diff)
    for parser in (p_roofline, p_diff):
        parser.add_argument("--backend", choices=("cuda", "vulkan", "cpu"), help="Backend of a legacy trace")
        parser.add_argument("--device-index", type=int, help="Device ordinal of a legacy trace")
        parser.add_argument("--device-uuid", help="Device UUID of a legacy trace")

    p_longctx = sub.add_parser("longctx-audit", help="Audit passkey recovery across prompt lengths, depths and KV types")
    p_longctx.add_argument("--fusionrt", required=True, help="Path to the fusionrt executable")
    p_longctx.add_argument("--model", required=True, help="Path to the GGUF model")
    p_longctx.add_argument("--lengths", default="8192,32768", help="Comma-separated approximate prompt token counts")
    p_longctx.add_argument("--kv-types", default=",".join(AUDIT_KV_TYPES), help="Comma-separated KV types (f16, q8_0)")
    p_longctx.add_argument("--max-seq", type=int, help="Fixed context capacity in tokens (default: adjust to the engine's token count)")
    p_longctx.add_argument("--profile", help="Hardware profile JSON for fusionrt")
    p_longctx.add_argument("--seed", type=int, default=42)
    p_longctx.add_argument("--passkey", help="Expected answer (defaults to a six-digit passkey derived from seed)")
    p_longctx.add_argument("--steps", type=int, default=16, help="Maximum generated tokens per prompt")
    p_longctx.add_argument("--needle-depth", action="append", help="Fraction of filler before the needle (default: 0.5, comma-separated or repeated)")
    p_longctx.add_argument("--spec-mtp", action="store_true", help="Enable native fusionrt MTP")
    p_longctx.add_argument("--slots", type=int, help="Fusionrt server session slots")
    p_longctx.add_argument("--out", help="Write the JSON summary to this path")
    p_longctx.add_argument("--md", help="Write the Markdown report to this path")
    p_longctx.set_defaults(func=_cmd_longctx_audit)

    p_suite = sub.add_parser("suite", help="Run kernprobe + inferpeak + fusionrt unified pipeline and validate reports")
    p_suite.add_argument("--out-dir", default="./suite_out", help="Output directory for validated reports")
    p_suite.add_argument("--device", type=int, default=None, help="CUDA device index for the suite")
    p_suite.add_argument("--inferpeak", default=None, help="Path to inferpeak executable")
    p_suite.add_argument("--fusionrt", default=None, help="Path to fusionrt executable")
    p_suite.add_argument("--quick", action="store_true", help="Pass --quick to inferpeak")
    p_suite.add_argument("--skip-selftest", action="store_true")
    p_suite.add_argument("--no-triton", action="store_true")
    p_suite.add_argument("--no-vulkan", action="store_true")
    p_suite.set_defaults(func=_cmd_suite)

    p_mcp = sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP server")
    p_mcp.set_defaults(func=lambda _args: run_mcp_stdio())

    p_ui = sub.add_parser("ui", help="Launch unified 3-in-1 local WebUI dashboard")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--tls-cert", help="PEM TLS certificate chain for HTTPS")
    p_ui.add_argument("--tls-key", help="PEM TLS private key for HTTPS")
    p_ui.add_argument("--data-dir", default=None, help="Directory holding inferpeak.json & fusionrt_bench.json")
    p_ui.add_argument("--inferpeak", default=None)
    p_ui.add_argument("--fusionrt", default=None)
    p_ui.add_argument("--llama-dir", default=None, help="Directory containing llama-completion.exe / llama-bench.exe")
    p_ui.add_argument("--device", type=int, default=None)
    p_ui.add_argument("--no-open", action="store_true", help="Do not auto-open the browser")
    p_ui.set_defaults(
        func=lambda args: run_webui(
            build_ui_config(
                data_dir=args.data_dir,
                inferpeak=args.inferpeak,
                fusionrt=args.fusionrt,
                llama_dir=args.llama_dir,
                device_index=args.device,
            ),
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
        )
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("bench", "audit"):
        try:
            args.resolved_device = resolve_device(args.device)
        except DeviceSelectionError as exc:
            payload = json.dumps({"status": "error", "error": exc.details}, indent=2) + "\n"
            if args.out:
                Path(args.out).write_text(payload, encoding="utf-8")
            sys.stderr.write(payload)
            return 2
        with device_context(args.resolved_device):
            return int(args.func(args))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
