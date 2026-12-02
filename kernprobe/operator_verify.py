"""FP32 differential verification for packed linear and non-causal attention."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import torch

LINEAR_FORMATS = ("Q4_K", "Q4_KA", "Q5_KA", "Q6_K", "NVFP4")
DEFAULT_QK_MODES = ("native", "int8_qk")
QK_MODES = (*DEFAULT_QK_MODES, "int8_qk_fp8_pv")
ACTIVATION_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
_FLOAT_DTYPES = {torch.float32, *ACTIVATION_DTYPES.values()}


@dataclass(frozen=True)
class PrecisionGate:
    max_rel_l2: float
    max_abs_rtol: float
    min_cosine: float
    min_snr_db: float
    max_abs_atol: float = 1e-5

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError("Precision gate limits must be finite")
        if min(self.max_rel_l2, self.max_abs_atol, self.max_abs_rtol) < 0 or not -1 <= self.min_cosine <= 1:
            raise ValueError("Error limits must be nonnegative and min_cosine must be in [-1, 1]")


_PRECISION_GATES = {
    "fp32": PrecisionGate(5e-5, 2e-4, 0.99999, 85),
    "fp16": PrecisionGate(0.002, 0.005, 0.99999, 53),
    "bf16": PrecisionGate(0.012, 0.02, 0.9999, 38),
    "int8_qk": PrecisionGate(0.025, 0.05, 0.9995, 32),
    "int8_qk_fp8_pv": PrecisionGate(0.055, 0.10, 0.9985, 25.2),
    "packed_k": PrecisionGate(0.02, 0.035, 0.9995, 33),
    "nvfp4": PrecisionGate(0.15, 0.24, 0.988, 16),
}


def _check_float(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must be a strided FP32, FP16, or BF16 tensor")
    if not tensor.numel():
        raise ValueError(f"{name} must be nonempty")


def _cpu_fp32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=torch.float32).numpy()


def validate_attention_scale(scale: float | None) -> None:
    limits = np.finfo(np.float32)
    if scale is not None and not float(limits.smallest_subnormal) <= scale <= float(limits.max):
        raise ValueError("Attention scale must be positive and representable in FP32")


def _compare(target: torch.Tensor, reference: np.ndarray, tier: str, gate: PrecisionGate | None,
             *, contract: tuple[torch.device, torch.dtype] | None) -> dict:
    _check_float(target, "target output")
    if tuple(target.shape) != reference.shape:
        raise ValueError(f"Output shape mismatch: target={tuple(target.shape)}, reference={reference.shape}")
    if contract is not None:
        device, dtype = contract
        if target.device != device:
            raise ValueError(f"Output device mismatch: target={target.device}, expected={device}")
        if target.dtype != dtype:
            raise ValueError(f"Output dtype mismatch: target={target.dtype}, expected={dtype}")
    gate = _PRECISION_GATES[tier] if gate is None else gate
    # FP64 reductions keep the measurements independent of output rounding.
    actual, expected = _cpu_fp32(target).astype(np.float64), reference.astype(np.float64)
    finite_actual, finite_expected = np.isfinite(actual), np.isfinite(expected)
    bad = ~(finite_actual & finite_expected)
    metrics = dict.fromkeys(("rel_l2", "max_abs", "cosine", "snr_db"))
    abs_limit = None
    failed = []
    if bad.any():
        worst = int(bad.argmax())
        failed.append("nonfinite")
        snr_state = "unavailable"
    else:
        delta = actual - expected
        abs_delta = np.abs(delta)
        worst = int(abs_delta.argmax())
        max_abs = float(abs_delta.flat[worst])
        abs_limit = gate.max_abs_atol + gate.max_abs_rtol * float(np.abs(expected).max())
        ref_norm, err_norm, out_norm = (float(np.linalg.norm(a.ravel())) for a in (expected, delta, actual))
        rel_l2 = err_norm / ref_norm if ref_norm else (math.inf if err_norm else 0.0)
        if ref_norm and out_norm:
            cosine = float(np.clip(np.dot(expected.ravel(), actual.ravel()) / (ref_norm * out_norm), -1, 1))
        else:
            cosine = 1.0 if ref_norm == out_norm else 0.0
        snr = math.inf if not err_norm else (-20 * math.log10(rel_l2) if ref_norm else -math.inf)
        snr_state = "exact" if not err_norm else ("finite" if ref_norm else "zero_reference")
        metrics.update(rel_l2=rel_l2 if math.isfinite(rel_l2) else None, max_abs=max_abs,
                       cosine=cosine, snr_db=snr if math.isfinite(snr) else None)
        if rel_l2 > gate.max_rel_l2:
            failed.append("rel_l2")
        if max_abs > abs_limit:
            failed.append("max_abs")
        if cosine < gate.min_cosine:
            failed.append("cosine")
        if snr < gate.min_snr_db:
            failed.append("snr_db")
    return {
        "passed": not failed,
        "precision_tier": tier,
        "thresholds": {**asdict(gate), "max_abs_limit": abs_limit},
        "failed_checks": failed,
        "shape": list(reference.shape),
        "target_dtype": str(target.dtype).removeprefix("torch."),
        "target_device": str(target.device),
        "metrics": {**metrics, "snr_state": snr_state},
        "nonfinite": {"target": int((~finite_actual).sum()), "reference": int((~finite_expected).sum())},
        "worst_element": {
            "coords": [int(i) for i in np.unravel_index(worst, reference.shape)],
            "target": float(actual.flat[worst]) if finite_actual.flat[worst] else None,
            "reference": float(expected.flat[worst]) if finite_expected.flat[worst] else None,
            "abs_error": metrics["max_abs"],
        },
    }


@torch.no_grad()
def verify_packed_linear(
    target: Callable[[torch.Tensor, Any, torch.Tensor | None], torch.Tensor],
    x: torch.Tensor,
    packed_weight: Any,
    reference_weight: torch.Tensor,
    *,
    storage_format: str,
    bias: torch.Tensor | None = None,
    gate: PrecisionGate | None = None,
    strict_output: bool = False,
) -> dict:
    """Check target(x, packed_weight, bias) vs FP32 linear on independently decoded [N,K] weights.

    The reference uses the delivered x and bias before any internal activation quantization.
    Opaque packed_weight is passed only to the target, never to the oracle.
    Set strict_output to require the device and dtype of x.
    """
    if storage_format not in LINEAR_FORMATS:
        raise ValueError(f"Unsupported packed linear format {storage_format!r}")
    _check_float(x, "x")
    _check_float(reference_weight, "reference_weight")
    if reference_weight.dtype != torch.float32:
        raise ValueError("reference_weight must be independently decoded FP32 weights")
    if x.ndim < 1 or reference_weight.ndim != 2 or x.shape[-1] != reference_weight.shape[-1]:
        raise ValueError("Expected x [..., K] and reference_weight [N, K]")
    if bias is not None:
        _check_float(bias, "bias")
        if bias.shape != reference_weight.shape[:1]:
            raise ValueError("Expected bias [N]")
    with np.errstate(over="ignore", invalid="ignore"):
        reference = _cpu_fp32(x) @ _cpu_fp32(reference_weight).T
        if bias is not None:
            reference += _cpu_fp32(bias)
    tier = "nvfp4" if storage_format == "NVFP4" else "packed_k"
    contract = (x.device, x.dtype) if strict_output else None
    return _compare(target(x, packed_weight, bias), reference, tier, gate, contract=contract)


@torch.no_grad()
def verify_attention(
    target: Callable[..., torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_mode: str = "native",
    scale: float | None = None,
    query_block_size: int = 256,
    gate: PrecisionGate | None = None,
    strict_output: bool = False,
) -> dict:
    """Check target(q,k,v,qk_mode=...,scale=...) vs FP32 unmasked BHLD attention.

    Rows are chunked along the query axis, but each softmax covers all keys. The oracle
    never quantizes Q/K. NumPy CPU matmuls avoid CUDA TF32 and PyTorch autocast settings.
    Set strict_output to require the device and dtype of q.
    """
    if qk_mode not in QK_MODES:
        raise ValueError(f"Unsupported Q/K mode {qk_mode!r}")
    for tensor, name in ((q, "q"), (k, "k"), (v, "v")):
        _check_float(tensor, name)
    if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2]
            or q.shape[-1] != k.shape[-1]):
        raise ValueError("Expected [B,H,Lq,D] query and matching [B,H,Lkv,D] key and value")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must share a dtype and device")
    if type(query_block_size) is not int or query_block_size < 1:
        raise ValueError("query_block_size must be a positive integer")
    validate_attention_scale(scale)
    effective_scale = 1 / math.sqrt(q.shape[-1]) if scale is None else scale
    q32, kt32, v32 = _cpu_fp32(q), _cpu_fp32(k).swapaxes(-1, -2), _cpu_fp32(v)
    reference = np.empty(q.shape, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for start in range(0, q.shape[-2], query_block_size):
            block = slice(start, start + query_block_size)
            scores = (q32[..., block, :] @ kt32) * np.float32(effective_scale)
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            reference[..., block, :] = scores @ v32
    tier = qk_mode if qk_mode != "native" else next(
        (name for name, dtype in ACTIVATION_DTYPES.items() if q.dtype == dtype), "fp32"
    )
    contract = (q.device, q.dtype) if strict_output else None
    return _compare(target(q, k, v, qk_mode=qk_mode, scale=scale), reference, tier, gate, contract=contract)
