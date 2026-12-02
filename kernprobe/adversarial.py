"""Adversarial input generator, OOB canary guards, and CUDA Graph capture safety checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

PRIME_SHAPES_2D: list[tuple[int, int]] = [
    (1, 71),
    (7, 71),
    (13, 71),
    (129, 71),
]


def supports_dtype(dtype: torch.dtype, device: str | torch.device = "cuda") -> bool:
    """Return True if dtype can be allocated and basic-copied on the device."""
    try:
        t = torch.zeros((2,), dtype=dtype, device=device)
        _ = t.to(torch.float32)
        return True
    except Exception:
        return False


def make_strided_view(base: torch.Tensor, mode: str) -> torch.Tensor:
    """Create a non-contiguous or offset view from a larger base tensor.

    Modes:
    - contiguous: unchanged contiguous tensor
    - transpose: 2D/ND last-two-dims transpose (non-contiguous strides)
    - strided_slice: step-2 / step-3 slicing across dims
    - broadcast: zero-stride expanded dimension
    - offset_1: storage_offset >= 1 via base[1:] unaligned slice
    """
    if mode == "contiguous":
        return base
    if mode == "transpose":
        if base.ndim < 2:
            return base.unsqueeze(0).transpose(0, 1)
        return base.transpose(-1, -2)
    if mode == "strided_slice":
        slices = tuple(slice(None, None, 2 if i % 2 == 0 else 3) for i in range(base.ndim))
        return base[slices]
    if mode == "broadcast":
        if base.ndim == 0:
            return base.expand(4, 7)
        shape = list(base.shape)
        # Collapse dim 0 to 1 and broadcast it back out (stride 0)
        reduced = base.select(0, 0).unsqueeze(0)
        return reduced.expand(max(shape[0], 3), *shape[1:])
    if mode == "offset_1":
        if base.numel() < 2:
            raise ValueError("base tensor needs at least 2 elements for offset_1")
        if base.ndim == 1:
            return base[1:]
        # Offset along flattened storage by 1 element while preserving 2D+ view
        flat = base.reshape(-1)
        needed = (base.shape[0] - 1) * max(1, base.numel() // base.shape[0])
        if flat.numel() <= needed + 1:
            return base[1:]
        return flat[1 : 1 + needed].view(base.shape[0] - 1, *base.shape[1:])
    raise ValueError(f"Unknown strided view mode: {mode!r}")


class CanaryGuard:
    """Wraps a tensor inside sentinel head/tail guard regions to catch OOB writes."""

    def __init__(
        self,
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cuda",
        guard_elems: int = 256,
        fill_value: float = 0.0,
        sentinel: float = 1337.25,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.guard_elems = int(guard_elems)
        self.sentinel = float(sentinel)

        payload_elems = 1
        for d in self.shape:
            payload_elems *= int(d)
        self.payload_elems = payload_elems
        total_elems = payload_elems + 2 * self.guard_elems

        if dtype.is_floating_point:
            self.backing = torch.full((total_elems,), self.sentinel, dtype=dtype, device=self.device)
            self.payload = self.backing[self.guard_elems : self.guard_elems + payload_elems].view(*self.shape)
            self.payload.fill_(fill_value)
            self._expected_head = torch.full((self.guard_elems,), self.sentinel, dtype=dtype, device=self.device)
            self._expected_tail = torch.full((self.guard_elems,), self.sentinel, dtype=dtype, device=self.device)
        else:
            sentinel_int = 0x5A if dtype in (torch.int8, torch.uint8) else 1337
            self.backing = torch.full((total_elems,), sentinel_int, dtype=dtype, device=self.device)
            self.payload = self.backing[self.guard_elems : self.guard_elems + payload_elems].view(*self.shape)
            self.payload.fill_(int(fill_value))
            self._expected_head = torch.full((self.guard_elems,), sentinel_int, dtype=dtype, device=self.device)
            self._expected_tail = torch.full((self.guard_elems,), sentinel_int, dtype=dtype, device=self.device)

    def check_oob(self) -> tuple[bool, dict[str, Any]]:
        """Return (oob_detected, details) by checking head and tail canary regions."""
        head = self.backing[: self.guard_elems]
        tail = self.backing[self.guard_elems + self.payload_elems :]
        head_bad = int((head != self._expected_head).sum().item())
        tail_bad = int((tail != self._expected_tail).sum().item())
        detected = (head_bad > 0) or (tail_bad > 0)
        return detected, {
            "head_corrupted_elems": head_bad,
            "tail_corrupted_elems": tail_bad,
            "guard_elems": self.guard_elems,
        }


def make_extreme_tensor(
    shape: Sequence[int],
    dtype: torch.dtype,
    device: str | torch.device,
    mode: str,
    scale_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Create tensors populated with numerical edge cases in fp64 first, then cast.

    When generating paired (fp64_ref, target) inputs, pass ``scale_dtype=target_dtype``
    so subnormal magnitudes match the target dtype's subnormal range in both tensors.
    """
    numel = 1
    for d in shape:
        numel *= int(d)

    eff_dtype = scale_dtype if scale_dtype is not None else dtype

    if mode == "signed_zeros":
        vals = torch.tensor([0.0, -0.0], dtype=torch.float64, device=device)
        t = vals.repeat((numel + 1) // 2)[:numel].reshape(*shape)
    elif mode == "infs_nans":
        vals = torch.tensor([1.0, -1.0, float("inf"), float("-inf"), float("nan"), 0.0], dtype=torch.float64, device=device)
        t = vals.repeat((numel + 5) // 6)[:numel].reshape(*shape)
    elif mode == "f16_overflow_edges":
        # Values near fp16 max (65504): individually valid in fp16, sum overflows fp16 if accumulated in fp16!
        vals = torch.tensor([65504.0, 32768.0, 16384.0, -65504.0, 65500.0, 1.0], dtype=torch.float64, device=device)
        t = vals.repeat((numel + 5) // 6)[:numel].reshape(*shape)
    elif mode == "subnormals":
        sub_val = 5.9604645e-8 if eff_dtype == torch.float16 else 1.4012985e-45
        if eff_dtype == torch.bfloat16:
            sub_val = 9.1835496e-41
        elif eff_dtype == torch.float64:
            sub_val = 5e-324
        vals = torch.tensor([sub_val, -sub_val, sub_val * 4.0, 0.0], dtype=torch.float64, device=device)
        t = vals.repeat((numel + 3) // 4)[:numel].reshape(*shape)
    elif mode == "all_masked":
        t = torch.full(tuple(shape), float("-inf"), dtype=torch.float64, device=device)
    else:
        raise ValueError(f"Unknown extreme mode: {mode!r}")

    return t if dtype == torch.float64 else t.to(dtype)


@dataclass
class AdversarialCase:
    name: str
    category: str
    inputs_fp64: tuple[torch.Tensor, ...]
    inputs_target: tuple[torch.Tensor, ...]
    mask: torch.Tensor | None = None
    notes: str = ""


def generate_adversarial_suite(
    target_dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cuda",
    seed: int = 42,
    include_extremes: bool = True,
) -> list[AdversarialCase]:
    """Generate a comprehensive adversarial test suite for 2D/vector GPU kernels."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cases: list[AdversarialCase] = []

    def _rand_pair(shape: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        cpu_t = torch.randn(tuple(shape), generator=gen, dtype=torch.float64)
        fp64 = cpu_t.to(device=device)
        tgt = fp64.to(dtype=target_dtype)
        return fp64, tgt

    # 1. Prime / unaligned shapes (M=1,7,13,129, K=71)
    for m, k in PRIME_SHAPES_2D:
        a64, at = _rand_pair((m, k))
        cases.append(
            AdversarialCase(
                name=f"prime_shape_{m}x{k}",
                category="prime_shape",
                inputs_fp64=(a64,),
                inputs_target=(at,),
                notes=f"Unaligned prime shape ({m}, {k})",
            )
        )

    # 2. Non-contiguous strides (transpose, strided slice, broadcast)
    base64, base_t = _rand_pair((71, 29))
    cases.append(
        AdversarialCase(
            name="stride_transpose_29x71",
            category="stride",
            inputs_fp64=(make_strided_view(base64, "transpose"),),
            inputs_target=(make_strided_view(base_t, "transpose"),),
            notes="Transposed non-contiguous strides",
        )
    )

    slice_base64, slice_base_t = _rand_pair((27, 213))
    cases.append(
        AdversarialCase(
            name="stride_slice_step2_step3",
            category="stride",
            inputs_fp64=(make_strided_view(slice_base64, "strided_slice"),),
            inputs_target=(make_strided_view(slice_base_t, "strided_slice"),),
            notes="Strided slice [::2, ::3]",
        )
    )

    bcast_base64, bcast_base_t = _rand_pair((13, 71))
    cases.append(
        AdversarialCase(
            name="stride_broadcast_zero",
            category="stride",
            inputs_fp64=(make_strided_view(bcast_base64, "broadcast"),),
            inputs_target=(make_strided_view(bcast_base_t, "broadcast"),),
            notes="Zero-stride broadcast view",
        )
    )

    # 3. Unaligned base offset (tensor[1:])
    off_base64, off_base_t = _rand_pair((14, 71))
    cases.append(
        AdversarialCase(
            name="offset_unaligned_1",
            category="offset",
            inputs_fp64=(make_strided_view(off_base64, "offset_1"),),
            inputs_target=(make_strided_view(off_base_t, "offset_1"),),
            notes="Unaligned storage_offset=1 slice",
        )
    )

    if include_extremes:
        # 4. Numeric extremes (generate in fp64 with target scale, then cast so both see identical inputs)
        for mode in ("signed_zeros", "infs_nans", "f16_overflow_edges", "subnormals"):
            e64 = make_extreme_tensor((13, 71), torch.float64, device=device, mode=mode, scale_dtype=target_dtype)
            et = e64 if target_dtype == torch.float64 else e64.to(target_dtype)
            cases.append(
                AdversarialCase(
                    name=f"extreme_{mode}",
                    category="extreme",
                    inputs_fp64=(e64,),
                    inputs_target=(et,),
                    notes=f"Numerical extreme mode: {mode}",
                )
            )

        # 5. All-masked route
        v64, vt = _rand_pair((7, 71))
        all_false_mask = torch.zeros((7, 71), dtype=torch.bool, device=device)
        cases.append(
            AdversarialCase(
                name="all_masked_route",
                category="all_masked",
                inputs_fp64=(v64,),
                inputs_target=(vt,),
                mask=all_false_mask,
                notes="All-False boolean mask route",
            )
        )

    return cases


@dataclass
class GraphSafetyResult:
    safe: bool
    capture_ok: bool
    replay_ok: bool
    replay_matches_eager: bool
    max_diff: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe": self.safe,
            "capture_ok": self.capture_ok,
            "replay_ok": self.replay_ok,
            "replay_matches_eager": self.replay_matches_eager,
            "max_diff": self.max_diff,
            "error": self.error,
        }


def check_cuda_graph_safety(
    fn: Callable[..., torch.Tensor],
    inputs: Sequence[torch.Tensor],
    warmup: int = 3,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> GraphSafetyResult:
    """Verify that a GPU callable captures and replays cleanly under CUDA Graphs.

    Run deliberately invalid captures in a disposable process: PyTorch may not
    restore its allocator or RNG bookkeeping after CUDA invalidates a capture.
    """
    if not torch.cuda.is_available():
        return GraphSafetyResult(
            safe=False,
            capture_ok=False,
            replay_ok=False,
            replay_matches_eager=False,
            error="CUDA unavailable",
        )

    try:
        # Eager reference run on default stream
        with torch.no_grad():
            eager_out = fn(*inputs)
            if isinstance(eager_out, tuple):
                eager_out = eager_out[0]
            eager_ref = eager_out.detach().clone()
            torch.cuda.synchronize()
    except Exception as exc:
        return GraphSafetyResult(
            safe=False,
            capture_ok=False,
            replay_ok=False,
            replay_matches_eager=False,
            error=f"Eager baseline failed: {type(exc).__name__}: {exc}",
        )

    # Warmup on a non-default stream as required for CUDA Graph capture
    s = torch.cuda.Stream()
    try:
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(max(1, warmup)):
                _ = fn(*inputs)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
    except Exception as exc:
        return GraphSafetyResult(
            safe=False,
            capture_ok=False,
            replay_ok=False,
            replay_matches_eager=False,
            error=f"Warmup failed: {type(exc).__name__}: {exc}",
        )

    graph = torch.cuda.CUDAGraph()
    static_inputs = [x.detach().clone() for x in inputs]
    try:
        # Restore the caller's stream even if torch.cuda.graph.__exit__ raises.
        with torch.cuda.stream(s), torch.cuda.graph(graph, stream=s):
            captured_out = fn(*static_inputs)
            if isinstance(captured_out, tuple):
                captured_out = captured_out[0]
    except Exception as exc:
        # Synchronize/reset stream error state if needed
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return GraphSafetyResult(
            safe=False,
            capture_ok=False,
            replay_ok=False,
            replay_matches_eager=False,
            error=f"CUDA Graph capture failed: {type(exc).__name__}: {exc}",
        )

    try:
        # Zero output buffer if writable to ensure replay actually writes fresh values
        if isinstance(captured_out, torch.Tensor) and captured_out.is_floating_point():
            captured_out.zero_()
        for src, dst in zip(inputs, static_inputs):
            if dst.shape == src.shape and dst.dtype == src.dtype:
                dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
    except Exception as exc:
        return GraphSafetyResult(
            safe=False,
            capture_ok=True,
            replay_ok=False,
            replay_matches_eager=False,
            error=f"CUDA Graph replay failed: {type(exc).__name__}: {exc}",
        )

    try:
        a = eager_ref.to(torch.float64)
        b = captured_out.detach().to(torch.float64)
        finite_mask = torch.isfinite(a) & torch.isfinite(b)
        if torch.any(finite_mask):
            max_diff = float(torch.max(torch.abs(a[finite_mask] - b[finite_mask])).item())
        else:
            max_diff = 0.0
        nan_match = torch.equal(torch.isnan(a), torch.isnan(b))
        inf_match = torch.equal(torch.isinf(a), torch.isinf(b)) & torch.equal(torch.sign(a) * torch.isinf(a), torch.sign(b) * torch.isinf(b))
        # Also verify allclose tolerance
        all_ok = nan_match and inf_match and bool(
            torch.allclose(a[finite_mask], b[finite_mask], atol=atol, rtol=rtol) if torch.any(finite_mask) else True
        )
        return GraphSafetyResult(
            safe=all_ok,
            capture_ok=True,
            replay_ok=True,
            replay_matches_eager=all_ok,
            max_diff=max_diff,
            error=None if all_ok else f"Graph replay diverged from eager (max_diff={max_diff:.6g})",
        )
    except Exception as exc:
        return GraphSafetyResult(
            safe=False,
            capture_ok=True,
            replay_ok=True,
            replay_matches_eager=False,
            error=f"Replay comparison failed: {type(exc).__name__}: {exc}",
        )
