"""Isolated clean and intentionally invalid CUDA Graph captures for self-tests."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from kernprobe.adversarial import check_cuda_graph_safety
from kernprobe.runners import CudaDllRunner
from kernprobe.selftest.torch_faults import torch_buggy_graph_capture_sync, torch_clean_graph_safe


def run_graph_probe(backend: str, device: str, dll_path: Path | None = None) -> dict:
    # On capture_end failure PyTorch can retain the invalid capture's allocator/RNG
    # state. Run each negative control last in its own CUDA process.
    command = [sys.executable, "-m", __name__, backend, device]
    if dll_path is not None:
        command.append(str(dll_path))
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if proc.returncode:
        raise RuntimeError(f"{backend} graph probe exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout)


def _probe(backend: str, device: str, dll_path: str | None = None) -> dict:
    with torch.cuda.device(device):
        x = torch.randn((1024,), dtype=torch.float32, device=device)
        if backend == "cuda" and dll_path is not None:
            runner = CudaDllRunner(dll_path)
            out = torch.empty_like(x)

            def clean(t):
                stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                runner.call_tensor_kernel("clean_scale_f32_stream", [t, out, t.numel(), 2.0, stream])
                return out

            def buggy(t):
                stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                runner.call_tensor_kernel("buggy_graph_capture_alloc", [t, out, t.numel(), stream])
                return out
        elif backend == "pytorch":
            clean, buggy = torch_clean_graph_safe, torch_buggy_graph_capture_sync
        else:
            raise ValueError(f"Invalid graph probe backend or missing DLL: {backend}")
        return {"clean": check_cuda_graph_safety(clean, [x]).to_dict(),
                "buggy": check_cuda_graph_safety(buggy, [x]).to_dict()}


if __name__ == "__main__":
    print(json.dumps(_probe(*sys.argv[1:]), allow_nan=False))
