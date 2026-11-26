"""Intentionally buggy and clean PyTorch ops for fault-injection self-tests."""

from __future__ import annotations

import torch


def torch_buggy_f16_accum(x: torch.Tensor) -> torch.Tensor:
    """Sums along last dim directly in fp16 (overflows at >65504 even when terms cancel)."""
    acc = torch.zeros(x.shape[:-1], dtype=torch.float16, device=x.device)
    for k in range(x.shape[-1]):
        acc = acc + x[..., k].to(torch.float16)
    return acc


def torch_clean_f16_accum(x: torch.Tensor) -> torch.Tensor:
    """Sums along last dim in fp32 then casts to fp16."""
    return x.to(torch.float32).sum(dim=-1).to(torch.float16)


def torch_buggy_graph_capture_sync(x: torch.Tensor) -> torch.Tensor:
    """Illegal host synchronization (.item()) inside CUDA Graph capture."""
    s = float(x.sum().item())
    return x * (2.0 if s >= 0.0 else -2.0)


def torch_clean_graph_safe(x: torch.Tensor) -> torch.Tensor:
    """Graph-safe tensor scale without host sync."""
    return x * 2.0


def torch_clean_identity(x: torch.Tensor) -> torch.Tensor:
    """Graph-safe identity op preserving subnormals and fp16 edge values."""
    return x.clone()
