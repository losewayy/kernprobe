"""High-precision FP64 differential auditor and minimal repro auto-shrinker."""

from __future__ import annotations

import base64
import math
import textwrap
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch


@dataclass
class AuditThresholds:
    max_abs: float | None = None
    rel_l2: float = 1e-2
    min_cosine: float = 0.999
    min_sqnr_db: float = 30.0
    max_ulp_p99: float | None = None
    allow_oob: bool = False


def _dtype_label(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, str):
        return dtype.lower()
    mapping = {
        torch.float64: "fp64",
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.int8: "int8",
        torch.uint8: "uint8",
    }
    if hasattr(torch, "float8_e4m3fn") and dtype == torch.float8_e4m3fn:
        return "fp8_e4m3fn"
    if hasattr(torch, "float8_e5m2") and dtype == torch.float8_e5m2:
        return "fp8_e5m2"
    return mapping.get(dtype, str(dtype).replace("torch.", ""))


def decode_fp4_e2m1(packed_or_codes: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Decode FP4 E2M1 nibble codes (0..15) or packed uint8 (2 nibbles/byte) to float64."""
    # E2M1 lookup table: sign (bit 3), exp (bits 2..1, bias=1), mant (bit 0)
    lut = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        dtype=torch.float64,
        device=packed_or_codes.device,
    )
    codes = packed_or_codes.to(torch.long) & 0xF
    return lut[codes] * float(scale)


def _compute_ulp_array(target_np: np.ndarray, ref_fp64: np.ndarray, dtype_name: str) -> np.ndarray:
    """Compute element-wise ULP distance on the target representation's precision grid."""
    if dtype_name in ("fp16", "float16"):
        with np.errstate(over="ignore", invalid="ignore"):
            t_cast = target_np.astype(np.float16)
            r_cast = ref_fp64.astype(np.float16)
        t_bits = t_cast.view(np.uint16).astype(np.int64)
        r_bits = r_cast.view(np.uint16).astype(np.int64)
        t_ord = np.where((t_bits & 0x8000) != 0, 0x8000 - (t_bits & 0x7FFF), 0x8000 + t_bits)
        r_ord = np.where((r_bits & 0x8000) != 0, 0x8000 - (r_bits & 0x7FFF), 0x8000 + r_bits)
        return np.abs(t_ord - r_ord).astype(np.float64)

    if dtype_name in ("bf16", "bfloat16"):
        # Round fp32 to bf16 top 16 bits
        with np.errstate(over="ignore", invalid="ignore"):
            t_f32 = target_np.astype(np.float32).view(np.uint32) >> 16
            r_f32 = ref_fp64.astype(np.float32).view(np.uint32) >> 16
        t_bits = t_f32.astype(np.int64)
        r_bits = r_f32.astype(np.int64)
        t_ord = np.where((t_bits & 0x8000) != 0, 0x8000 - (t_bits & 0x7FFF), 0x8000 + t_bits)
        r_ord = np.where((r_bits & 0x8000) != 0, 0x8000 - (r_bits & 0x7FFF), 0x8000 + r_bits)
        return np.abs(t_ord - r_ord).astype(np.float64)

    if dtype_name in ("fp32", "float32"):
        with np.errstate(over="ignore", invalid="ignore"):
            t_bits = target_np.astype(np.float32).view(np.uint32).astype(np.int64)
            r_bits = ref_fp64.astype(np.float32).view(np.uint32).astype(np.int64)
        t_ord = np.where((t_bits & 0x80000000) != 0, 0x80000000 - (t_bits & 0x7FFFFFFF), 0x80000000 + t_bits)
        r_ord = np.where((r_bits & 0x80000000) != 0, 0x80000000 - (r_bits & 0x7FFFFFFF), 0x80000000 + r_bits)
        return np.abs(t_ord - r_ord).astype(np.float64)

    if dtype_name in ("fp64", "float64"):
        t_bits = target_np.astype(np.float64).view(np.uint64)
        r_bits = ref_fp64.astype(np.float64).view(np.uint64)
        # Signed-magnitude to lexicographic order using int64 safely via float spacing
        spacing = np.abs(np.spacing(ref_fp64.astype(np.float64)))
        spacing = np.where(spacing == 0.0, 1e-308, spacing)
        diff = np.abs(target_np.astype(np.float64) - ref_fp64.astype(np.float64))
        return np.where(t_bits == r_bits, 0.0, diff / spacing)

    # Quantized types (int8, fp8, fp4): measure normalized error vs local quantization step
    if dtype_name.startswith("fp8"):
        # E4M3 has 3 mantissa bits -> 1 ULP ~ |x| / 8; E5M2 has 2 mantissa bits -> |x| / 4
        mant_bits = 2 if "e5m2" in dtype_name else 3
        ulp_step = np.maximum(np.abs(ref_fp64) / (1 << mant_bits), 2.0 ** (-9 if mant_bits == 3 else -16))
        return np.abs(target_np.astype(np.float64) - ref_fp64) / ulp_step
    if dtype_name in ("fp4", "fp4_e2m1"):
        ulp_step = np.maximum(np.abs(ref_fp64) / 2.0, 0.5)
        return np.abs(target_np.astype(np.float64) - ref_fp64) / ulp_step
    if dtype_name in ("int8", "uint8", "q8_0"):
        return np.abs(target_np.astype(np.float64) - ref_fp64)

    spacing = np.maximum(np.abs(np.spacing(ref_fp64.astype(np.float32))), 1e-38)
    return np.abs(target_np.astype(np.float64) - ref_fp64) / spacing


def audit_tensors(
    target: torch.Tensor,
    reference_fp64: torch.Tensor,
    target_dtype_label: str | None = None,
    thresholds: AuditThresholds | None = None,
    oob_detected: bool = False,
    repro_script: str | None = None,
) -> dict[str, Any]:
    """Compare target tensor (FP16/BF16/INT8/FP8/FP4/FP32) against FP64 reference."""
    if thresholds is None:
        thresholds = AuditThresholds()

    if target.shape != reference_fp64.shape:
        raise ValueError(f"Shape mismatch: target={tuple(target.shape)} vs ref={tuple(reference_fp64.shape)}")

    dtype_label = target_dtype_label or _dtype_label(target.dtype)
    ref_np = reference_fp64.detach().to(dtype=torch.float64, device="cpu").numpy()
    tgt_np_raw = target.detach().to(device="cpu")
    if tgt_np_raw.dtype == torch.bfloat16:
        tgt_f64 = tgt_np_raw.to(torch.float32).numpy().astype(np.float64)
        tgt_ulp_in = tgt_np_raw.to(torch.float32).numpy()
    else:
        tgt_f64 = tgt_np_raw.to(torch.float64).numpy()
        tgt_ulp_in = tgt_np_raw.numpy() if tgt_np_raw.dtype in (torch.float16, torch.float32, torch.float64) else tgt_f64

    num_elements = int(ref_np.size)
    if num_elements == 0:
        return {
            "reference_dtype": "fp64",
            "target_dtype": dtype_label,
            "num_elements": 0,
            "passed": not oob_detected,
            "max_abs": 0.0,
            "rel_l2": 0.0,
            "cosine_similarity": 1.0,
            "sqnr_db": 120.0,
            "ulp": {"p50": 0.0, "p99": 0.0, "max": 0.0},
            "max_error_coords": [],
            "nan_mismatch_count": 0,
            "inf_mismatch_count": 0,
            "oob_detected": bool(oob_detected),
            "repro_script": repro_script,
        }

    ref_nan = np.isnan(ref_np)
    tgt_nan = np.isnan(tgt_f64)
    nan_mismatch = ref_nan ^ tgt_nan
    nan_mismatch_count = int(np.sum(nan_mismatch))

    ref_inf = np.isinf(ref_np)
    tgt_inf = np.isinf(tgt_f64)
    inf_sign_mismatch = (ref_inf ^ tgt_inf) | (ref_inf & tgt_inf & (np.sign(ref_np) != np.sign(tgt_f64)))
    inf_mismatch_count = int(np.sum(inf_sign_mismatch))

    both_finite = np.isfinite(ref_np) & np.isfinite(tgt_f64)
    if np.any(both_finite):
        r_fin = ref_np[both_finite]
        t_fin = tgt_f64[both_finite]
        err_vec = t_fin - r_fin
        fin_indices = np.flatnonzero(both_finite)
        rel_idx = int(np.argmax(np.abs(err_vec)))
        flat_idx = int(fin_indices[rel_idx])
        max_coords = [int(c) for c in np.unravel_index(flat_idx, ref_np.shape)]
        max_abs = float(np.abs(err_vec[rel_idx]))
        max_ref_val = float(r_fin[rel_idx])
        max_tgt_val = float(t_fin[rel_idx])

        ref_l2 = float(np.linalg.norm(r_fin))
        err_l2 = float(np.linalg.norm(err_vec))
        rel_l2 = err_l2 / ref_l2 if ref_l2 > 0.0 else (0.0 if err_l2 == 0.0 else float("inf"))

        tgt_l2 = float(np.linalg.norm(t_fin))
        if ref_l2 > 0.0 and tgt_l2 > 0.0:
            cosine_similarity = float(np.clip(np.dot(r_fin, t_fin) / (ref_l2 * tgt_l2), -1.0, 1.0))
        elif ref_l2 == 0.0 and tgt_l2 == 0.0:
            cosine_similarity = 1.0
        else:
            cosine_similarity = 0.0

        sig_power = float(np.mean(r_fin ** 2))
        noise_power = float(np.mean(err_vec ** 2))
        if noise_power == 0.0:
            sqnr_db = 120.0
        elif sig_power == 0.0:
            sqnr_db = -120.0
        else:
            sqnr_db = float(10.0 * math.log10(sig_power / noise_power))

        ulps = _compute_ulp_array(tgt_ulp_in, ref_np, dtype_label)[both_finite]
        ulp_p50 = float(np.percentile(ulps, 50))
        ulp_p99 = float(np.percentile(ulps, 99))
        ulp_max = float(np.max(ulps))
    else:
        # No finite overlapping pairs: locate first mismatch if any
        mismatch_mask = nan_mismatch | inf_sign_mismatch
        if np.any(mismatch_mask):
            flat_idx = int(np.argmax(mismatch_mask))
            max_coords = [int(c) for c in np.unravel_index(flat_idx, ref_np.shape)]
        else:
            max_coords = [0] * ref_np.ndim
        max_abs = 0.0 if (nan_mismatch_count == 0 and inf_mismatch_count == 0) else None
        max_ref_val = None
        max_tgt_val = None
        rel_l2 = 0.0 if (nan_mismatch_count == 0 and inf_mismatch_count == 0) else None
        cosine_similarity = 1.0 if (nan_mismatch_count == 0 and inf_mismatch_count == 0) else None
        sqnr_db = 120.0 if (nan_mismatch_count == 0 and inf_mismatch_count == 0) else None
        ulp_p50 = 0.0
        ulp_p99 = 0.0
        ulp_max = 0.0

    # If a NaN/Inf mismatch occurred while finite elements looked ok, point max_error_coords to the mismatch
    if (nan_mismatch_count > 0 or inf_mismatch_count > 0):
        bad_idx = int(np.argmax(nan_mismatch | inf_sign_mismatch))
        max_coords = [int(c) for c in np.unravel_index(bad_idx, ref_np.shape)]
        max_ref_val = float(ref_np.flat[bad_idx]) if np.isfinite(ref_np.flat[bad_idx]) else None
        max_tgt_val = float(tgt_f64.flat[bad_idx]) if np.isfinite(tgt_f64.flat[bad_idx]) else None

    passed = True
    if oob_detected and not thresholds.allow_oob:
        passed = False
    if nan_mismatch_count > 0 or inf_mismatch_count > 0:
        passed = False
    if rel_l2 is None or (math.isfinite(rel_l2) and rel_l2 > thresholds.rel_l2) or not math.isfinite(rel_l2):
        passed = False
    if cosine_similarity is None or cosine_similarity < thresholds.min_cosine:
        passed = False
    if sqnr_db is None or sqnr_db < thresholds.min_sqnr_db:
        passed = False
    if thresholds.max_abs is not None and (max_abs is None or max_abs > thresholds.max_abs):
        passed = False
    if thresholds.max_ulp_p99 is not None and ulp_p99 > thresholds.max_ulp_p99:
        passed = False

    def _clean(v: float | None) -> float | None:
        if v is None:
            return None
        if math.isnan(v) or math.isinf(v):
            return None
        return round(float(v), 8)

    return {
        "reference_dtype": "fp64",
        "target_dtype": dtype_label,
        "num_elements": num_elements,
        "passed": passed,
        "max_abs": _clean(max_abs),
        "rel_l2": _clean(rel_l2),
        "cosine_similarity": _clean(cosine_similarity),
        "sqnr_db": _clean(sqnr_db),
        "ulp": {
            "p50": _clean(ulp_p50),
            "p99": _clean(ulp_p99),
            "max": _clean(ulp_max),
        },
        "max_error_coords": max_coords,
        "max_error_values": {
            "reference": _clean(max_ref_val),
            "target": _clean(max_tgt_val),
            "abs_diff": _clean(max_abs),
        },
        "nan_mismatch_count": nan_mismatch_count,
        "inf_mismatch_count": inf_mismatch_count,
        "oob_detected": bool(oob_detected),
        "repro_script": repro_script,
    }


def _slice_tensor(t: torch.Tensor, new_shape: Sequence[int]) -> torch.Tensor:
    slices = tuple(slice(0, s) for s in new_shape)
    return t[slices]


def shrink_failing_inputs(
    predicate_fails: Callable[[tuple[torch.Tensor, ...]], bool],
    failing_inputs: Sequence[torch.Tensor],
    min_dim: int = 1,
) -> tuple[torch.Tensor, ...]:
    """Delta-debug shrink tensor dimensions while preserving failure and non-contiguous layout."""
    current = tuple(failing_inputs)
    if not current or not predicate_fails(current):
        return current

    # Determine shrinkable dimensions across leading tensor
    # If multiple tensors share dimensions, shrink matching axes together
    max_ndim = max(t.ndim for t in current)
    for dim in range(max_ndim):
        while True:
            dim_sizes = [t.shape[dim] for t in current if t.ndim > dim]
            if not dim_sizes or max(dim_sizes) <= min_dim:
                break
            # Try halving the dimension size on tensors that have this dim
            changed = False
            candidate_list = []
            for t in current:
                if t.ndim > dim and t.shape[dim] > min_dim:
                    half = max(min_dim, t.shape[dim] // 2)
                    slices = [slice(None)] * t.ndim
                    slices[dim] = slice(0, half)
                    candidate_list.append(t[tuple(slices)])
                    changed = True
                else:
                    candidate_list.append(t)
            if not changed:
                break
            candidate = tuple(candidate_list)
            try:
                still_fails = predicate_fails(candidate)
            except Exception:
                still_fails = True
            if still_fails:
                current = candidate
            else:
                # Try upper half or binary-search exact boundary between half and full
                lo = max(min_dim, max(dim_sizes) // 2)
                hi = max(dim_sizes)
                best = current
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    mid_list = []
                    for t in current:
                        if t.ndim > dim and t.shape[dim] > mid:
                            slices = [slice(None)] * t.ndim
                            slices[dim] = slice(0, mid)
                            mid_list.append(t[tuple(slices)])
                        else:
                            mid_list.append(t)
                    cand_mid = tuple(mid_list)
                    try:
                        fails_mid = predicate_fails(cand_mid)
                    except Exception:
                        fails_mid = True
                    if fails_mid:
                        best = cand_mid
                        hi = mid
                    else:
                        lo = mid
                current = best
                break
    return current


def emit_repro_script(
    case_name: str,
    shrunk_inputs: Sequence[torch.Tensor],
    target_spec: str,
    ref_spec: str | None = None,
    audit_result: dict[str, Any] | None = None,
    *,
    reference_inputs: Sequence[torch.Tensor] | None = None,
) -> str:
    """Generate a minimal standalone Python repro script with embedded tensor shapes/strides/values."""
    tensor_lines = []
    for idx, t in enumerate((*shrunk_inputs, *(reference_inputs or ()))):
        dtype = str(t.dtype)
        if t.numel():
            cpu_t = t.detach().resolve_conj().resolve_neg().cpu()
            raw = cpu_t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            encoded = base64.b64encode(zlib.compress(raw)).decode("ascii")
            tensor_lines.append(f"    t{idx}_vals = restore_values({list(t.shape)}, {dtype}, device,")
            tensor_lines.extend(f"        {line!r}" for line in textwrap.wrap(encoded, width=76))
            tensor_lines.append("    )")
        else:
            tensor_lines.append(f"    t{idx}_vals = torch.empty({list(t.shape)}, dtype={dtype}, device=device)")
        if t.stride() != torch.empty(t.shape, device="meta").stride():
            tensor_lines.append(
                f"    t{idx} = torch.empty_strided({list(t.shape)}, {list(t.stride())}, dtype={dtype}, device=device)"
            )
            axes = ["0:1" if size > 1 and stride == 0 else ":" for size, stride in zip(t.shape, t.stride())]
            view = f"[{', '.join(axes)}]" if "0:1" in axes else ""
            tensor_lines.append(f"    t{idx}{view}.copy_(t{idx}_vals{view})")
        else:
            tensor_lines.append(f"    t{idx} = t{idx}_vals")

    inputs_tuple = ", ".join(f"t{i}" for i in range(len(shrunk_inputs)))
    if reference_inputs is None:
        ref_args = ", ".join(f"t{i}_vals.to(torch.float64)" for i in range(len(shrunk_inputs)))
    else:
        ref_args = ", ".join(f"t{len(shrunk_inputs) + i}" for i in range(len(reference_inputs)))
    ref_lines = (
        f"    ref_fn = load_callable({ref_spec!r})\n"
        f"    ref_out = ref_fn({ref_args})"
        if ref_spec
        else "    # Compare against your FP64 reference implementation\n    ref_out = None"
    )
    summary = ""
    if audit_result is not None:
        summary = (
            f"# Failure summary: rel_l2={audit_result.get('rel_l2')}, "
            f"max_abs={audit_result.get('max_abs')}, coords={audit_result.get('max_error_coords')}, "
            f"oob={audit_result.get('oob_detected')}\n"
        )

    return (
        f"{f'Minimal auto-shrunk reproducer for {case_name}.'!r}\n"
        f"{summary}"
        "import base64\n"
        "import zlib\n\n"
        "import torch\n"
        "from kernprobe.runners import load_callable\n"
        "from kernprobe.auditor import audit_tensors\n\n"
        "def restore_values(shape, dtype, device, encoded):\n"
        "    # Preserve the original bits, including special floats and wide integers.\n"
        "    raw = bytearray(zlib.decompress(base64.b64decode(encoded)))\n"
        "    return torch.frombuffer(raw, dtype=dtype).reshape(shape).to(device)\n\n"
        "def main():\n"
        "    device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "    torch.manual_seed(0)\n"
        + "\n".join(tensor_lines)
        + "\n"
        + ref_lines
        + "\n"
        + f"    target_fn = load_callable({target_spec!r})\n"
        + f"    out = target_fn({inputs_tuple})\n"
        + "    if ref_out is not None:\n"
        + "        res = audit_tensors(out, ref_out.to(torch.float64))\n"
        + "        print(res)\n"
        + "        assert res['passed'], f'Reproduced failure: {res}'\n\n"
        + "if __name__ == '__main__':\n"
        + "    main()\n"
    )
