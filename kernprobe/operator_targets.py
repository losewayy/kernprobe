"""Native target adapters: the ComfyUI packed bridge and fusionrt's versioned C ABI."""

from __future__ import annotations

import ctypes as C
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from kernprobe.operator_cases import LinearCase, PackedFixture


def _half_bytes(scale: np.ndarray) -> np.ndarray:
    return scale.astype("<f2").view(np.uint8).reshape(-1, 2)


def _k_weight(fmt: str, n: int, k: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack legal GGUF blocks from logical codes, retaining the decoded FP32 values."""
    blocks = n * (k // 256)
    if fmt in ("Q4_K", "Q5_K"):
        codes = rng.integers(0, 32 if fmt == "Q5_K" else 16, (blocks, 8, 32), dtype=np.uint8)
        scales = rng.integers(1, 64, (blocks, 8), dtype=np.uint8)
        mins = rng.integers(1, 64, (blocks, 8), dtype=np.uint8)
        d = rng.integers(2, 9, blocks).astype(np.float32) / np.float32(4096)
        dmin = rng.integers(2, 9, blocks).astype(np.float32) / np.float32(512)
        parts = [
            _half_bytes(d), _half_bytes(dmin),
            scales[:, :4] | ((scales[:, 4:] >> 4) << 6),
            mins[:, :4] | ((mins[:, 4:] >> 4) << 6),
            (scales[:, 4:] & 15) | ((mins[:, 4:] & 15) << 4),
        ]
        if fmt == "Q5_K":
            shifts = np.arange(8, dtype=np.uint8)[None, :, None]
            parts.append(np.bitwise_or.reduce((codes >> 4) << shifts, axis=1))
        parts.append(((codes[:, ::2, :] & 15) | (codes[:, 1::2, :] << 4)).reshape(blocks, 128))
        raw = np.concatenate(parts, axis=1)
        exact = (d[:, None] * scales)[..., None] * codes - (dmin[:, None] * mins)[..., None]
    elif fmt == "Q6_K":
        codes = rng.integers(0, 64, (blocks, 2, 4, 32), dtype=np.uint8)
        scales = rng.integers(-127, 128, (blocks, 16), dtype=np.int8)
        d = rng.integers(2, 9, blocks).astype(np.float32) / np.float32(65536)
        lo = (codes[:, :, :2, :] & 15) | ((codes[:, :, 2:, :] & 15) << 4)
        hi = codes >> 4
        hi = hi[:, :, 0, :] | (hi[:, :, 1, :] << 2) | (hi[:, :, 2, :] << 4) | (hi[:, :, 3, :] << 6)
        raw = np.concatenate((lo.reshape(blocks, 128), hi.reshape(blocks, 64), scales.view(np.uint8), _half_bytes(d)), axis=1)
        exact = (d[:, None] * scales)[..., None] * (codes.reshape(blocks, 16, 16).astype(np.float32) - 32)
    else:
        raise ValueError(f"Unsupported GGUF source format: {fmt}")
    return torch.from_numpy(raw.reshape(n, -1)), torch.from_numpy(exact.reshape(n, k))


def _nvfp4_weight(n: int, k: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    # High-nibble first E2M1 codes, one positive E4M3 scale per 16 values.
    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
    scale_idx = rng.integers(0, 4, (n, k // 16), dtype=np.uint8)
    scale_bytes = np.array([0x30, 0x34, 0x38, 0x3C], dtype=np.uint8)[scale_idx]
    scales = np.array([0.5, 0.75, 1, 1.5], dtype=np.float32)[scale_idx]
    global_scale = 0.0625
    exact = lut[codes] * (np.repeat(scales, 16, axis=1) * global_scale)
    packed = (codes[:, ::2] << 4) | codes[:, 1::2]
    return torch.from_numpy(packed), torch.from_numpy(scale_bytes), global_scale, torch.from_numpy(exact)


def prepare_comfy_linear(case: LinearCase, device: torch.device, seed: int) -> PackedFixture:
    """Build a synthetic fixture and run the real packed operator; never use a dense fallback."""
    if device.type != "cuda":
        raise ValueError("ComfyUI-FusionRT packed operators require CUDA")
    from fusionrt_comfy import ops_bridge as bridge

    if not bridge.is_available():
        raise RuntimeError(f"ComfyUI-FusionRT native extension unavailable: {bridge.load_error()}")
    fmt, n, k = case.storage_format, case.out_features, case.in_features
    rng = np.random.default_rng(seed)
    if fmt == "NVFP4":
        if not bridge.nvfp4_device_supported(device):
            raise RuntimeError("The native NVFP4 operator is unavailable on this CUDA device")
        raw, linear_scales, scale, reference = _nvfp4_weight(n, k, rng)
        scales = bridge.nvfp4_swizzle_scales(linear_scales.to(device))

        def target(x, packed, bias):
            qdata, scales, weight_scale = packed
            return bridge.nvfp4_linear(x, qdata, scales, weight_scale, bias, dtype=x.dtype)

        return PackedFixture((raw.to(device), scales, scale), reference, target)

    if not bridge.is_cuda_device_supported(device):
        raise RuntimeError(bridge.cuda_device_unsupported_reason(device))
    source_format = {"Q4_KA": "Q4_K", "Q5_KA": "Q5_K"}.get(fmt, fmt)
    raw, reference = _k_weight(source_format, n, k, rng)
    if fmt != source_format:
        raw, actual_format = bridge.repack_weight_cpu(raw, source_format, n, k, dst_format=fmt)
        if actual_format != fmt:
            raise RuntimeError(f"Expected {fmt} repack, got {actual_format}")

    def target(x, packed, bias):
        return bridge.quantized_linear(x, packed, bias, n, fmt)

    return PackedFixture(raw.to(device), reference, target)


class _Strides(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("batch", "head", "row")]


class _AttentionDesc(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ("batch", "heads", "query_len", "kv_len", "head_dim", "dtype", "precision")]
    _fields_ += [("scale", C.c_float)] + [(name, _Strides) for name in ("q", "k", "v", "out")]


_ATTENTION_DTYPES = {torch.float16: 0, torch.bfloat16: 1}
_ATTENTION_PRECISIONS = {"native": 0, "int8_qk": 1}
_ATTENTION_FP8_PV = 2
_ATTENTION_STATUS = {0: "ok", 1: "invalid argument", 2: "unsupported", 3: "CUDA error"}


def _check_attention_layout(query, version=1):
    query.argtypes = [C.POINTER(C.c_uint32), C.c_size_t]
    query.restype = C.c_size_t
    expected = (
        C.sizeof(_AttentionDesc), C.sizeof(_Strides), C.sizeof(C.c_size_t),
        *(getattr(t, name).offset for t in (_AttentionDesc, _Strides) for name, _ in t._fields_),
        *_ATTENTION_DTYPES.values(), *_ATTENTION_PRECISIONS.values(), *_ATTENTION_STATUS,
    )
    if version == 2:
        expected += (_ATTENTION_FP8_PV, 1 << _ATTENTION_FP8_PV)
    actual = (C.c_uint32 * len(expected))()
    if query(actual, len(actual)) != len(actual) or tuple(actual) != expected:
        raise RuntimeError(f"Incompatible fusionrt attention v{version} descriptor, enums, or platform ABI")


class FusionRTAttention:
    """Enqueue the versioned native operator (or its companion benchmark shim) on the current stream."""

    def __init__(self, library: str | Path):
        with ExitStack() as stack:
            if os.name == "nt" and (cuda_path := os.environ.get("CUDA_PATH")):
                for directory in (Path(cuda_path) / "bin" / "x64", Path(cuda_path) / "bin"):
                    if directory.is_dir():
                        stack.enter_context(os.add_dll_directory(str(directory)))
            self._lib = C.CDLL(str(Path(library).resolve()))
        if hasattr(self._lib, "fusionrt_ops_attention_layout_v1"):
            names = ("fusionrt_ops_attention_layout", "fusionrt_ops_attention_workspace_bytes",
                     "fusionrt_ops_attention_noncausal", "fusionrt_ops_attention_capabilities")
        else:
            names = ("bench_attention_layout", "bench_workspace", "bench_attention", "bench_attention_capabilities")
        layout, workspace, attention, capabilities = names
        try:
            _check_attention_layout(getattr(self._lib, f"{layout}_v1"))
            self._workspace, self._attention = self._bind(workspace, attention, 1)
        except AttributeError as exc:
            raise RuntimeError("Rebuild the fusionrt attention library with the versioned v1 layout probe") from exc
        self._capabilities_v2 = None
        if hasattr(self._lib, f"{layout}_v2"):
            _check_attention_layout(getattr(self._lib, f"{layout}_v2"), version=2)
            self._workspace_v2, self._attention_v2 = self._bind(workspace, attention, 2)
            self._capabilities_v2 = getattr(self._lib, f"{capabilities}_v2")
            self._capabilities_v2.argtypes = [C.c_int, C.POINTER(C.c_uint32)]
            self._capabilities_v2.restype = C.c_int

    def _bind(self, workspace_name, attention_name, version):
        workspace = getattr(self._lib, f"{workspace_name}_v{version}")
        attention = getattr(self._lib, f"{attention_name}_v{version}")
        workspace.argtypes = [C.POINTER(_AttentionDesc), C.POINTER(C.c_size_t)]
        attention.argtypes = [C.POINTER(_AttentionDesc), *([C.c_void_p] * 5), C.c_size_t, C.c_void_p]
        workspace.restype = attention.restype = C.c_int
        return workspace, attention

    @staticmethod
    def _check(status: int, stage: str) -> None:
        if status:
            reason = _ATTENTION_STATUS.get(status, "unknown status")
            raise RuntimeError(f"fusionrt attention {stage}: {reason} ({status})")

    def __call__(self, q, k, v, *, qk_mode, scale):
        dtype = _ATTENTION_DTYPES.get(q.dtype)
        fp8_pv = qk_mode == "int8_qk_fp8_pv"
        precision = _ATTENTION_FP8_PV if fp8_pv else _ATTENTION_PRECISIONS.get(qk_mode)
        if q.device.type != "cuda" or dtype is None or precision is None:
            raise ValueError("FusionRT attention requires CUDA FP16/BF16 and a supported precision mode")
        if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2]
                or q.shape[-1] != k.shape[-1] or any(
                    t.device != q.device or t.dtype != q.dtype or t.stride(-1) != 1 for t in (q, k, v))):
            raise ValueError("FusionRT attention requires matching BHLD tensors with contiguous head elements")
        b, h, lq, d = q.shape
        dimensions = (b, h, lq, k.shape[2], d)
        if not all(0 < size < (1 << 32) for size in dimensions):
            raise ValueError("FusionRT attention dimensions must be positive uint32 values")
        with torch.cuda.device(q.device):
            workspace_query, enqueue = self._workspace, self._attention
            if fp8_pv:
                if self._capabilities_v2 is None:
                    raise RuntimeError("Rebuild the fusionrt attention library with the v2 layout and entry points")
                caps = C.c_uint32()
                self._check(self._capabilities_v2(q.device.index, C.byref(caps)), "capability query")
                if not caps.value & (1 << _ATTENTION_FP8_PV):
                    raise RuntimeError("FusionRT attention INT8 QK + FP8 PV is unavailable on this build and device")
                workspace_query, enqueue = self._workspace_v2, self._attention_v2
            out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            desc = _AttentionDesc(*dimensions, dtype, precision, 0.0 if scale is None else scale,
                                  *(_Strides(*t.stride()[:3]) for t in (q, k, v, out)))
            size = C.c_size_t()
            self._check(workspace_query(C.byref(desc), C.byref(size)), "workspace query")
            # Allocated and consumed on the same PyTorch stream; safe for the caching allocator.
            workspace = torch.empty(size.value, dtype=torch.uint8, device=q.device) if size.value else None
            stream = torch.cuda.current_stream(q.device)
            for tensor in (q, k, v):
                tensor.record_stream(stream)
            self._check(enqueue(C.byref(desc), q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                                        workspace.data_ptr() if workspace is not None else None, size.value,
                                        stream.cuda_stream), "launch")
        return out
