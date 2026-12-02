"""Model-independent operator cases, deterministic inputs, and suite reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Callable

import torch

from kernprobe.device import device_metadata
from kernprobe.operator_verify import (
    ACTIVATION_DTYPES, DEFAULT_QK_MODES, LINEAR_FORMATS, validate_attention_scale, verify_attention, verify_packed_linear,
)


@dataclass(frozen=True)
class LinearCase:
    storage_format: str
    dtype: str
    rows: int
    in_features: int
    out_features: int
    bias: bool

    @property
    def id(self) -> str:
        return f"{self.storage_format}/{self.dtype}/{self.rows}x{self.in_features}x{self.out_features}"


@dataclass(frozen=True)
class AttentionCase:
    head_dim: int
    dtype: str
    qk_mode: str
    batch: int
    heads: int
    query_len: int
    kv_len: int
    layout: str
    scale: float | None

    @property
    def id(self) -> str:
        return f"hd{self.head_dim}/{self.dtype}/{self.qk_mode}/{self.query_len}x{self.kv_len}/{self.layout}"


@dataclass(frozen=True)
class PackedFixture:
    weight: Any
    reference_weight: torch.Tensor
    target: Callable[[torch.Tensor, Any, torch.Tensor | None], torch.Tensor]


def _randn(generator: torch.Generator, *shape: int) -> torch.Tensor:
    # Generate on CPU in FP32 so all devices see the same seed and rounding.
    return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")


def _run_linear(case: LinearCase, prepare: Callable, device: torch.device, seed: int, strict_output: bool) -> dict:
    fixture = prepare(case, device, seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = _randn(generator, case.rows, case.in_features).to(device=device, dtype=ACTIVATION_DTYPES[case.dtype])
    bias = (_randn(generator, case.out_features) * 0.1).to(device) if case.bias else None
    return verify_packed_linear(fixture.target, x, fixture.weight, fixture.reference_weight,
                                storage_format=case.storage_format, bias=bias, strict_output=strict_output)


def _run_attention(case: AttentionCase, target: Callable, device: torch.device, seed: int, strict_output: bool) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def make(length: int) -> torch.Tensor:
        if case.layout == "blhd":
            return _randn(generator, case.batch, length, case.heads, case.head_dim).to(
                device=device, dtype=ACTIVATION_DTYPES[case.dtype]).transpose(1, 2)
        return _randn(generator, case.batch, case.heads, length, case.head_dim).to(
            device=device, dtype=ACTIVATION_DTYPES[case.dtype])

    return verify_attention(target, make(case.query_len), make(case.kv_len), make(case.kv_len),
                            qk_mode=case.qk_mode, scale=case.scale, strict_output=strict_output)


def run_operator_suite(
    operator: str,
    target: Callable,
    *,
    target_name: str,
    requested_device: str,
    device: torch.device,
    seed: int,
    cases: list[LinearCase] | list[AttentionCase],
    strict_output: bool = False,
) -> dict:
    if not cases:
        raise ValueError("Verification requires at least one case")
    if operator not in ("linear", "attention"):
        raise ValueError(f"Unknown operator: {operator}")
    runner = _run_linear if operator == "linear" else _run_attention
    entries = []
    for case in cases:
        row = {"id": case.id, "parameters": asdict(case)}
        try:
            result = runner(case, target, device, seed, strict_output)
        except Exception as exc:
            row.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        else:
            row.update(status="pass" if result["passed"] else "fail", **result)
        entries.append(row)
    summary = {status: sum(row["status"] == status for row in entries) for status in ("pass", "fail", "error")}
    hw = device_metadata(requested_device, device)
    if device.type == "cuda":
        hw.update(name=torch.cuda.get_device_name(device), compute_capability=list(torch.cuda.get_device_capability(device)))
    return {
        "schema_version": "operator_verification.v1",
        "operator": operator,
        "target": target_name,
        "reference": {"dtype": "fp32", "backend": "numpy_cpu"},
        "device": hw,
        "seed": seed,
        "cases": entries,
        "summary": {**summary, "total": len(entries), "passed": summary["pass"] == len(entries)},
    }


def linear_cases(*, formats=None, dtypes=None, rows=None, in_features=512, out_features=128, bias=True) -> list[LinearCase]:
    formats = tuple(dict.fromkeys(formats or LINEAR_FORMATS))
    if any(in_features % (16 if fmt == "NVFP4" else 256) for fmt in formats):
        raise ValueError("in-features must be a multiple of 256 for K-quants and 16 for NVFP4")
    return [LinearCase(fmt, dtype, m, in_features, out_features, bias)
            for fmt, dtype, m in product(formats, dict.fromkeys(dtypes or ACTIVATION_DTYPES), dict.fromkeys(rows or (1, 17)))]


def attention_cases(*, head_dims=None, dtypes=None, qk_modes=None, seq_lens=None, kv_len=None,
                    batch=1, heads=2, layouts=None, scale=None) -> list[AttentionCase]:
    validate_attention_scale(scale)
    return [AttentionCase(d, dtype, mode, batch, heads, length, length if kv_len is None else kv_len, layout,
                          None if scale is None else float(scale))
            for d, dtype, mode, length, layout in product(
                dict.fromkeys(head_dims or (64, 128)), dict.fromkeys(dtypes or ACTIVATION_DTYPES),
                dict.fromkeys(qk_modes or DEFAULT_QK_MODES), dict.fromkeys(seq_lens or (73, 513, 4097)),
                dict.fromkeys(layouts or ("bhld",)))]


def format_operator_summary(report: dict) -> str:
    summary = report["summary"]
    lines = [f"{report['operator']} on {report['device']['resolved_device']}: "
             f"{summary['pass']}/{summary['total']} passed, {summary['fail']} failed, {summary['error']} errors"]
    for case in report["cases"]:
        if case["status"] == "error":
            lines.append(f"ERROR {case['id']}: {case['error']['type']}: {case['error']['message']}")
        elif case["status"] == "fail":
            metrics = ", ".join(f"{name}={value:.5g}" if isinstance(value, (int, float)) else f"{name}={value}"
                                for name, value in case["metrics"].items() if name != "snr_state")
            lines.append(f"FAIL  {case['id']}: {', '.join(case['failed_checks'])}; "
                         f"{metrics}; worst={case['worst_element']['coords']}")
    return "\n".join(lines)
