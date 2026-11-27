"""Fault-injection self-test suite verifying kernprobe catches 100% of injected GPU kernel bugs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from kernprobe.adversarial import (
    CanaryGuard,
    check_cuda_graph_safety,
    make_extreme_tensor,
    make_strided_view,
)
from kernprobe.auditor import AuditThresholds, audit_tensors, emit_repro_script, shrink_failing_inputs
from kernprobe.runners import CudaDllRunner, ExternalCliRunner, compile_cuda_dll, compile_vulkan_probe
from kernprobe.selftest.torch_faults import (
    torch_buggy_f16_accum,
    torch_buggy_graph_capture_sync,
    torch_clean_f16_accum,
    torch_clean_graph_safe,
)

SELFTEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = SELFTEST_DIR.parent.parent
BUILD_DIR = REPO_ROOT / "build"


def ensure_cuda_faults_dll(arch: str = "sm_120") -> Path:
    cu_src = SELFTEST_DIR / "cuda_faults.cu"
    ext = ".dll" if os.name == "nt" else ".so"
    dll_path = BUILD_DIR / f"kernprobe_faults_{arch}{ext}"
    if not dll_path.exists() or cu_src.stat().st_mtime > dll_path.stat().st_mtime:
        compile_cuda_dll(cu_src, dll_path, arch=arch)
    return dll_path


def ensure_vulkan_probe_exe() -> Path | None:
    cpp_src = SELFTEST_DIR / "vulkan_probe.cpp"
    comp_src = SELFTEST_DIR / "vulkan_probe.comp"
    ext = ".exe" if os.name == "nt" else ""
    exe_path = BUILD_DIR / f"vulkan_probe{ext}"
    spv_path = exe_path.with_suffix(".spv")
    try:
        needs_build = (
            not exe_path.exists()
            or not spv_path.exists()
            or cpp_src.stat().st_mtime > exe_path.stat().st_mtime
            or comp_src.stat().st_mtime > spv_path.stat().st_mtime
        )
        if needs_build:
            compile_vulkan_probe(cpp_src, comp_src, exe_path)
        return exe_path
    except Exception:
        return None


def _run_case(
    case_id: str,
    fault_class: str,
    backend: str,
    buggy_caught: bool,
    clean_passed: bool,
    details: dict[str, Any],
) -> dict[str, Any]:
    ok = bool(buggy_caught and clean_passed)
    return {
        "id": case_id,
        "fault_class": fault_class,
        "backend": backend,
        "buggy_caught": bool(buggy_caught),
        "clean_passed": bool(clean_passed),
        "passed": ok,
        "details": details,
    }


def run_fault_injection_suite(include_triton: bool = True, include_vulkan: bool = True) -> dict[str, Any]:
    """Run all 6 fault-injection classes + clean controls + auto-shrink + optional Vulkan probe."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run kernprobe GPU self-tests")

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    device = f"cuda:{device}"
    arch = f"sm_{props.major}{props.minor}"
    dll_path = ensure_cuda_faults_dll(arch=arch)
    runner = CudaDllRunner(dll_path)

    results: list[dict[str, Any]] = []

    # 1. Out-of-bounds write (CUDA DLL)
    n_oob = 521  # prime/unaligned count
    x_oob = torch.randn((n_oob,), dtype=torch.float32, device=device)
    ref_oob = x_oob.to(torch.float64) * 2.0

    guard_buggy = CanaryGuard((n_oob,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("buggy_oob_write_f32", [x_oob, guard_buggy.payload, n_oob, 2.0])
    torch.cuda.synchronize()
    oob_hit, oob_info = guard_buggy.check_oob()
    audit_oob_buggy = audit_tensors(guard_buggy.payload, ref_oob, oob_detected=oob_hit)

    guard_clean = CanaryGuard((n_oob,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("clean_scale_f32", [x_oob, guard_clean.payload, n_oob, 2.0])
    torch.cuda.synchronize()
    clean_hit, _ = guard_clean.check_oob()
    audit_oob_clean = audit_tensors(guard_clean.payload, ref_oob, oob_detected=clean_hit)
    results.append(
        _run_case(
            "cuda_oob_write",
            "out_of_bounds_write",
            "cuda",
            buggy_caught=(oob_hit and not audit_oob_buggy["passed"]),
            clean_passed=(not clean_hit and audit_oob_clean["passed"]),
            details={"oob_info": oob_info},
        )
    )

    # 2. FP16 accumulation overflow (CUDA DLL + PyTorch)
    x_ovf = make_extreme_tensor((7, 71), torch.float16, device, "f16_overflow_edges")
    # Ensure each row has positive overflow sum that cancels back into fp16 range if done in fp32!
    row_pattern = torch.tensor([65504.0, 32768.0, -65504.0, -32768.0, 12.5] + [0.0] * 66, dtype=torch.float16, device=device)
    x_ovf[:] = row_pattern.unsqueeze(0).expand(7, 71)
    ref_ovf = x_ovf.to(torch.float64).sum(dim=-1)

    out_ovf_bug = torch.empty((7,), dtype=torch.float16, device=device)
    runner.call_tensor_kernel("buggy_f16_row_sum", [x_ovf, out_ovf_bug, 7, 71])
    torch.cuda.synchronize()
    aud_ovf_bug = audit_tensors(out_ovf_bug, ref_ovf)

    out_ovf_clean = torch.empty((7,), dtype=torch.float16, device=device)
    runner.call_tensor_kernel("clean_f16_row_sum", [x_ovf, out_ovf_clean, 7, 71])
    torch.cuda.synchronize()
    aud_ovf_clean = audit_tensors(out_ovf_clean, ref_ovf)
    results.append(
        _run_case(
            "cuda_f16_accum_overflow",
            "f16_accumulation_overflow",
            "cuda",
            buggy_caught=(not aud_ovf_bug["passed"]),
            clean_passed=aud_ovf_clean["passed"],
            details={"buggy_inf_mismatch": aud_ovf_bug["inf_mismatch_count"], "clean_max_abs": aud_ovf_clean["max_abs"]},
        )
    )

    # PyTorch FP16 accum check
    pt_bug_out = torch_buggy_f16_accum(x_ovf)
    pt_clean_out = torch_clean_f16_accum(x_ovf)
    aud_pt_bug = audit_tensors(pt_bug_out, ref_ovf)
    aud_pt_clean = audit_tensors(pt_clean_out, ref_ovf)
    results.append(
        _run_case(
            "pytorch_f16_accum_overflow",
            "f16_accumulation_overflow",
            "pytorch",
            buggy_caught=(not aud_pt_bug["passed"]),
            clean_passed=aud_pt_clean["passed"],
            details={"buggy_inf_mismatch": aud_pt_bug["inf_mismatch_count"]},
        )
    )

    # 3. Missing sync (CUDA DLL non-default side stream without stream sync)
    n_sync = 262144
    x_sync = torch.ones((n_sync,), dtype=torch.float32, device=device) * 3.0
    ref_sync = x_sync.to(torch.float64) * 2.0
    # Copy out synchronously via default-stream kernel or D2H immediately after async side-stream launch
    out_sync_bug = torch.zeros((n_sync,), dtype=torch.float32, device=device)
    out_sync_snapshot = torch.zeros((n_sync,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("buggy_missing_sync_f32", [x_sync, out_sync_bug, n_sync])
    # Default stream copy happens without waiting on the non-blocking side stream!
    out_sync_snapshot.copy_(out_sync_bug)
    torch.cuda.synchronize()
    aud_sync_bug = audit_tensors(out_sync_snapshot, ref_sync)

    out_sync_clean = torch.zeros((n_sync,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("clean_scale_f32", [x_sync, out_sync_clean, n_sync, 2.0])
    torch.cuda.synchronize()
    aud_sync_clean = audit_tensors(out_sync_clean, ref_sync)
    results.append(
        _run_case(
            "cuda_missing_sync",
            "missing_sync",
            "cuda",
            buggy_caught=(not aud_sync_bug["passed"]),
            clean_passed=aud_sync_clean["passed"],
            details={"buggy_rel_l2": aud_sync_bug["rel_l2"], "clean_rel_l2": aud_sync_clean["rel_l2"]},
        )
    )

    # 4. Stride omission (CUDA DLL on transposed non-contiguous view)
    base_str = torch.arange(13 * 71, dtype=torch.float32, device=device).reshape(71, 13)
    x_trans = make_strided_view(base_str, "transpose")  # shape (13, 71), strides (1, 71)
    ref_trans = x_trans.to(torch.float64) * 2.0

    out_str_bug = torch.empty(x_trans.shape, dtype=torch.float32, device=device)
    runner.call_tensor_kernel("buggy_stride_omission_f32", [x_trans, out_str_bug, x_trans.shape[0], x_trans.shape[1]])
    torch.cuda.synchronize()
    aud_str_bug = audit_tensors(out_str_bug, ref_trans)

    out_str_clean = torch.empty(x_trans.shape, dtype=torch.float32, device=device)
    runner.call_tensor_kernel(
        "clean_strided_2d_f32",
        [x_trans, out_str_clean, x_trans.shape[0], x_trans.shape[1], x_trans.stride(0), x_trans.stride(1)],
    )
    torch.cuda.synchronize()
    aud_str_clean = audit_tensors(out_str_clean, ref_trans)
    results.append(
        _run_case(
            "cuda_stride_omission",
            "stride_omission",
            "cuda",
            buggy_caught=(not aud_str_bug["passed"]),
            clean_passed=aud_str_clean["passed"],
            details={"buggy_max_abs": aud_str_bug["max_abs"], "coords": aud_str_bug["max_error_coords"]},
        )
    )

    # 5. Shared-memory race (CUDA DLL missing __syncthreads)
    x_race = torch.ones((13, 1024), dtype=torch.float32, device=device)
    ref_race = x_race.to(torch.float64).sum(dim=-1)
    out_race_bug = torch.empty((13,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("buggy_shmem_race_sum", [x_race, out_race_bug, 13, 1024])
    torch.cuda.synchronize()
    aud_race_bug = audit_tensors(out_race_bug, ref_race, thresholds=AuditThresholds(rel_l2=1e-4, min_sqnr_db=40.0))

    out_race_clean = torch.empty((13,), dtype=torch.float32, device=device)
    runner.call_tensor_kernel("clean_shmem_sum", [x_race, out_race_clean, 13, 1024])
    torch.cuda.synchronize()
    aud_race_clean = audit_tensors(out_race_clean, ref_race, thresholds=AuditThresholds(rel_l2=1e-4, min_sqnr_db=40.0))
    results.append(
        _run_case(
            "cuda_shmem_race",
            "shared_mem_race",
            "cuda",
            buggy_caught=(not aud_race_bug["passed"]),
            clean_passed=aud_race_clean["passed"],
            details={"buggy_max_abs": aud_race_bug["max_abs"], "clean_max_abs": aud_race_clean["max_abs"]},
        )
    )

    # 6. CUDA Graph-capture alloc / sync (CUDA DLL + PyTorch)
    import ctypes
    x_g = torch.randn((1024,), dtype=torch.float32, device=device)
    out_g = torch.empty_like(x_g)

    def _cuda_buggy_graph_fn(inp: torch.Tensor) -> torch.Tensor:
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        runner.call_tensor_kernel("buggy_graph_capture_alloc", [inp, out_g, inp.numel(), stream_ptr])
        return out_g

    def _cuda_clean_graph_fn(inp: torch.Tensor) -> torch.Tensor:
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        runner.call_tensor_kernel("clean_scale_f32_stream", [inp, out_g, inp.numel(), 2.0, stream_ptr])
        return out_g

    g_bug_res = check_cuda_graph_safety(_cuda_buggy_graph_fn, [x_g])
    g_clean_res = check_cuda_graph_safety(_cuda_clean_graph_fn, [x_g])
    results.append(
        _run_case(
            "cuda_graph_capture_alloc",
            "graph_capture_alloc",
            "cuda",
            buggy_caught=(not g_bug_res.safe),
            clean_passed=g_clean_res.safe,
            details={"buggy_error": g_bug_res.error},
        )
    )

    pt_g_bug = check_cuda_graph_safety(torch_buggy_graph_capture_sync, [x_g])
    pt_g_clean = check_cuda_graph_safety(torch_clean_graph_safe, [x_g])
    results.append(
        _run_case(
            "pytorch_graph_capture_sync",
            "graph_capture_alloc",
            "pytorch",
            buggy_caught=(not pt_g_bug.safe),
            clean_passed=pt_g_clean.safe,
            details={"buggy_error": pt_g_bug.error},
        )
    )

    # 7. Triton fault-injection cases (OOB write + stride omission)
    if include_triton:
        from kernprobe.selftest.triton_faults import (
            triton_buggy_oob_write,
            triton_buggy_stride_omission,
            triton_clean_masked,
            triton_clean_strided,
        )

        # Triton stride omission
        t_bug_out = triton_buggy_stride_omission(x_trans)
        t_clean_out = triton_clean_strided(x_trans)
        aud_t_str_bug = audit_tensors(t_bug_out, ref_trans)
        aud_t_str_clean = audit_tensors(t_clean_out, ref_trans)
        results.append(
            _run_case(
                "triton_stride_omission",
                "stride_omission",
                "triton",
                buggy_caught=(not aud_t_str_bug["passed"]),
                clean_passed=aud_t_str_clean["passed"],
                details={"buggy_max_abs": aud_t_str_bug["max_abs"]},
            )
        )

        # Triton OOB write (prime shape 13x71 = 923 not multiple of 128!)
        x_t_oob = torch.randn((923,), dtype=torch.float32, device=device)
        ref_t_oob = x_t_oob.to(torch.float64) * 2.0
        t_guard_bug = CanaryGuard((923,), dtype=torch.float32, device=device)
        triton_buggy_oob_write(x_t_oob, t_guard_bug.payload)
        torch.cuda.synchronize()
        t_oob_hit, t_oob_info = t_guard_bug.check_oob()

        t_guard_clean = CanaryGuard((923,), dtype=torch.float32, device=device)
        triton_clean_masked(x_t_oob, t_guard_clean.payload)
        torch.cuda.synchronize()
        t_clean_hit, _ = t_guard_clean.check_oob()
        results.append(
            _run_case(
                "triton_oob_write",
                "out_of_bounds_write",
                "triton",
                buggy_caught=t_oob_hit,
                clean_passed=(not t_clean_hit),
                details={"oob_info": t_oob_info},
            )
        )

        # Auto-shrink verification on Triton buggy stride omission
        def _pred_fails(cands: tuple[torch.Tensor, ...]) -> bool:
            cand = cands[0]
            out_c = triton_buggy_stride_omission(cand)
            res_c = audit_tensors(out_c, cand.to(torch.float64) * 2.0)
            return not res_c["passed"]

        shrunk = shrink_failing_inputs(_pred_fails, [x_trans], min_dim=2)
        repro_src = emit_repro_script(
            "triton_stride_omission",
            shrunk,
            "kernprobe.selftest.triton_faults:triton_buggy_stride_omission",
            audit_result=aud_t_str_bug,
        )
        shrink_ok = shrunk[0].numel() < x_trans.numel() and "triton_buggy_stride_omission" in repro_src
        results.append(
            {
                "id": "auto_shrink_repro",
                "fault_class": "auto_shrink",
                "backend": "triton",
                "buggy_caught": shrink_ok,
                "clean_passed": True,
                "passed": shrink_ok,
                "details": {
                    "original_shape": list(x_trans.shape),
                    "shrunk_shape": list(shrunk[0].shape),
                    "repro_lines": len(repro_src.splitlines()),
                },
            }
        )

    # 8. Real Vulkan compute timestamp query + FP64 differential check
    if include_vulkan:
        vk_exe = ensure_vulkan_probe_exe()
        if vk_exe is not None:
            x_vk = torch.linspace(-4.0, 4.0, 4096, dtype=torch.float32)
            ref_vk = x_vk.to(torch.float64) * 2.0 + 1.0
            vk_runner = ExternalCliRunner(vk_exe)
            vk_res = vk_runner.run([x_vk], iters=15)
            aud_vk = audit_tensors(vk_res["output"], ref_vk, target_dtype_label="fp32")
            vk_ok = aud_vk["passed"] and vk_res["timing"]["samples_count"] == 15
            results.append(
                {
                    "id": "vulkan_timestamp_and_diff",
                    "fault_class": "vulkan_integration",
                    "backend": "vulkan",
                    "buggy_caught": True,
                    "clean_passed": vk_ok,
                    "passed": vk_ok,
                    "details": {
                        "device": vk_res["meta"].get("device_name"),
                        "median_us": vk_res["timing"]["median"],
                        "max_abs": aud_vk["max_abs"],
                    },
                }
            )
        else:
            results.append({
                "id": "vulkan_timestamp_and_diff",
                "fault_class": "vulkan_integration",
                "backend": "vulkan",
                "status": "skip",
                "passed": False,
                "details": {"reason": "Vulkan probe executable could not be built"},
            })

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "all_passed": total > 0 and passed == total,
        "results": results,
    }
