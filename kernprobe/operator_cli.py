"""CLI for the operator differential suites."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from kernprobe.device import DeviceSelectionError, device_context, resolve_device
from kernprobe.operator_cases import attention_cases, format_operator_summary, linear_cases, run_operator_suite
from kernprobe.operator_targets import FusionRTAttention, prepare_comfy_linear
from kernprobe.operator_verify import ACTIVATION_DTYPES, LINEAR_FORMATS, QK_MODES
from kernprobe.runners import load_callable


def _verify(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    if args.operator == "linear":
        cases = linear_cases(formats=args.format, dtypes=args.dtype, rows=args.rows, in_features=args.in_features,
                             out_features=args.out_features, bias=not args.no_bias)
        target_name = args.adapter or "fusionrt_comfy.ops_bridge"
        target = load_callable(args.adapter) if args.adapter else prepare_comfy_linear
        strict_output = args.adapter is None
    else:
        cases = attention_cases(head_dims=args.head_dim, dtypes=args.dtype, qk_modes=args.qk_mode,
                                seq_lens=args.seq_len, kv_len=args.kv_len, batch=args.batch, heads=args.heads,
                                layouts=args.layout, scale=args.scale)
        target_name = str(Path(args.library).resolve()) if args.library else args.target
        target = FusionRTAttention(args.library) if args.library else load_callable(args.target)
        strict_output = args.library is not None
    with device_context(device):
        return run_operator_suite(args.operator, target, target_name=target_name, requested_device=args.device,
                                  device=device, seed=args.seed, cases=cases, strict_output=strict_output)


def _run(args: argparse.Namespace) -> int:
    try:
        # Python target imports and execution may print diagnostics.
        with redirect_stdout(sys.stderr) if args.json else nullcontext():
            report = _verify(args)
        summary = format_operator_summary(report)
        status = 0 if report["summary"]["passed"] else 1
    except Exception as exc:
        error = exc.details if isinstance(exc, DeviceSelectionError) else {"type": type(exc).__name__, "message": str(exc)}
        report = {"schema_version": "operator_verification.v1", "operator": args.operator, "status": "error", "error": error}
        summary = f"ERROR: {error['message']}"
        status = 2

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        sys.stdout.write(payload)
    if args.out:
        try:
            Path(args.out).write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    print(summary, file=sys.stderr if args.json or status == 2 else sys.stdout)
    return status


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _seed(raw: str) -> int:
    value = int(raw)
    if not 0 <= value < 2**64:
        raise argparse.ArgumentTypeError("must be an unsigned 64-bit integer")
    return value


def add_operator_parser(parser: argparse.ArgumentParser) -> None:
    suite = parser.add_subparsers(dest="operator", required=True)
    linear = suite.add_parser("linear", help="Verify packed linear against FP32 on decoded weights")
    attention = suite.add_parser("attention", help="Verify non-causal attention against FP32")
    for command in (linear, attention):
        command.add_argument("--dtype", choices=tuple(ACTIVATION_DTYPES), action="append", help="Repeat to select dtypes (default: both)")
        command.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or CUDA index (default: auto)")
        command.add_argument("--seed", type=_seed, default=37)
        command.add_argument("--out", help="Write the JSON report to a file")
        command.add_argument("--json", action="store_true", help="Print JSON on stdout and the summary on stderr")
        command.set_defaults(func=_run)

    linear.add_argument("--format", choices=LINEAR_FORMATS, action="append", help="Repeat to select formats (default: all)")
    linear.add_argument("--rows", type=_positive_int, action="append", help="Repeat to select row counts (default: 1, 17)")
    linear.add_argument("--in-features", type=_positive_int, default=512)
    linear.add_argument("--out-features", type=_positive_int, default=128)
    linear.add_argument("--no-bias", action="store_true")
    linear.add_argument("--adapter", help="PackedFixture factory module:fn or file.py:fn (default: ComfyUI-FusionRT)")

    source = attention.add_mutually_exclusive_group(required=True)
    source.add_argument("--library", help="fusionrt shared library or fusionrt_attention_bench shim")
    source.add_argument("--target", help="Attention callable module:fn or file.py:fn")
    attention.add_argument("--head-dim", type=int, choices=(64, 128), action="append", help="Repeat to select head dimensions (default: both)")
    attention.add_argument("--qk-mode", choices=QK_MODES, action="append", help="Repeat to select Q/K modes (default: both)")
    attention.add_argument("--seq-len", type=_positive_int, action="append", help="Repeat to select query lengths (default: 73, 513, 4097)")
    attention.add_argument("--kv-len", type=_positive_int, help="Override the key/value length (default: same as query)")
    attention.add_argument("--batch", type=_positive_int, default=1)
    attention.add_argument("--heads", type=_positive_int, default=2)
    attention.add_argument("--layout", choices=("bhld", "blhd"), action="append", help="Input storage layout (default: bhld)")
    attention.add_argument("--scale", type=float, help="Attention score scale (default: 1/sqrt(head_dim))")
