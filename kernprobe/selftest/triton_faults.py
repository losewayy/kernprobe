"""Intentionally buggy and clean Triton kernels for fault-injection self-tests."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _triton_scale_2d_buggy_stride_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, x * 2.0, mask=mask)


@triton.jit
def _triton_scale_2d_clean_strided_kernel(
    x_ptr,
    y_ptr,
    rows,
    cols,
    stride_r,
    stride_c,
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0)
    c_offs = tl.arange(0, BLOCK_C)
    mask = (r < rows) & (c_offs < cols)
    x = tl.load(x_ptr + r * stride_r + c_offs * stride_c, mask=mask, other=0.0)
    tl.store(y_ptr + r * cols + c_offs, x * 2.0, mask=mask)


@triton.jit
def _triton_oob_write_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Bug: omits mask on tl.store! Writes past n_elements into guard canary.
    x = tl.load(x_ptr + offs, mask=offs < n_elements, other=0.0)
    tl.store(y_ptr + offs, x * 2.0)


def triton_buggy_stride_omission(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    grid = (triton.cdiv(n, 256),)
    _triton_scale_2d_buggy_stride_kernel[grid](x, out, n, BLOCK_SIZE=256)
    return out


def triton_clean_strided(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows, cols = x.shape
    block_c = triton.next_power_of_2(cols)
    grid = (rows,)
    _triton_scale_2d_clean_strided_kernel[grid](
        x, out, rows, cols, x.stride(0), x.stride(1), BLOCK_C=block_c
    )
    return out


def triton_buggy_oob_write(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    grid = (triton.cdiv(n, 128),)
    _triton_oob_write_kernel[grid](x, out, n, BLOCK_SIZE=128)
    return out


def triton_clean_masked(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    grid = (triton.cdiv(n, 128),)
    _triton_scale_2d_buggy_stride_kernel[grid](x.contiguous(), out, n, BLOCK_SIZE=128)
    return out
