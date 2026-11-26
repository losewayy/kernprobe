"""Tests for PyTorch/Triton, CUDA DLL, and External Vulkan CLI runners."""

import unittest

import torch

from kernprobe.auditor import audit_tensors
from kernprobe.runners import CudaDllRunner, ExternalCliRunner, load_callable
from kernprobe.selftest.suite import ensure_cuda_faults_dll, ensure_vulkan_probe_exe


class TestRunners(unittest.TestCase):
    def test_load_callable(self) -> None:
        fn = load_callable("kernprobe.selftest.torch_faults:torch_clean_graph_safe")
        x = torch.ones((4,), dtype=torch.float32)
        self.assertTrue(torch.equal(fn(x), x * 2.0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_dll_runner(self) -> None:
        props = torch.cuda.get_device_properties(0)
        dll_path = ensure_cuda_faults_dll(arch=f"sm_{props.major}{props.minor}")
        runner = CudaDllRunner(dll_path)
        x = torch.randn((129,), dtype=torch.float32, device="cuda")
        out = torch.empty_like(x)
        runner.call_tensor_kernel("clean_scale_f32", [x, out, x.numel(), 2.0])
        torch.cuda.synchronize()
        res = audit_tensors(out, x.to(torch.float64) * 2.0)
        self.assertTrue(res["passed"], res)

    def test_external_vulkan_cli_runner(self) -> None:
        exe = ensure_vulkan_probe_exe()
        if exe is None:
            self.skipTest("Vulkan SDK / glslc unavailable")
        runner = ExternalCliRunner(exe)
        x = torch.linspace(-2.0, 2.0, 512, dtype=torch.float32)
        res = runner.run([x], iters=10)
        self.assertEqual(res["timing"]["samples_count"], 10)
        aud = audit_tensors(res["output"], x.to(torch.float64) * 2.0 + 1.0, target_dtype_label="fp32")
        self.assertTrue(aud["passed"], aud)


if __name__ == "__main__":
    unittest.main()
