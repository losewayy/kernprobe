"""Tests for PyTorch/Triton, CUDA DLL, and External Vulkan CLI runners."""

import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kernprobe.auditor import audit_tensors
from kernprobe.runners import CudaDllRunner, ExternalCliRunner, compile_cuda_dll, find_companion_executable, load_callable
from kernprobe.selftest.suite import ensure_cuda_faults_dll, ensure_vulkan_probe_exe


class TestRunners(unittest.TestCase):
    def test_discover_sibling_builds_on_both_platforms_and_reject_shims(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for suffix in (".exe", "", ".cmd", ".bat"):
                path = directory / f"companion{suffix}"
                path.touch(mode=0o755)
            for platform, suffix in (("nt", ".exe"), ("posix", "")):
                with patch("kernprobe.runners.os", SimpleNamespace(
                    name=platform, fspath=os.fspath, access=os.access, X_OK=os.X_OK,
                )):
                    exe = find_companion_executable("companion", directory=directory)
                    self.assertEqual(exe.name, f"companion{suffix}")
                    for shim in (".cmd", ".bat"):
                        self.assertIsNone(find_companion_executable("companion", directory / f"companion{shim}"))

    @unittest.skipUnless(os.name == "nt", "Windows MSVC environment")
    def test_nvcc_receives_flags_as_native_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nvcc = folder / "nvcc.exe"
            include = str(folder / "headers 100%")
            output = folder / "test 100% result.dll"
            env = {"INCLUDE": "headers", "LIB": "libraries", "PATH": "sdk"}

            def compile_fixture(args, **kwargs):
                compiled = Path(args[args.index("-o") + 1])
                self.assertNotIn(" ", compiled.name)
                compiled.touch()
                return subprocess.CompletedProcess(args, 0, "", "")

            with (
                patch("kernprobe.runners.find_native_executable", return_value=nvcc),
                patch("kernprobe.runners._msvc_environment", return_value=env),
                patch("kernprobe.runners.subprocess.run", side_effect=compile_fixture) as run,
            ):
                compile_cuda_dll(folder / "source %1.cu", output, extra_flags=["-I", include])
            argv = run.call_args.args[0]
            self.assertEqual(argv[0], str(nvcc))
            self.assertEqual(argv[argv.index("-I") + 1], include)
            self.assertTrue(output.is_file())
            self.assertEqual(run.call_args.kwargs["env"], env)
            self.assertEqual(run.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)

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

    def test_external_cli_rejects_multiple_inputs_and_bfloat16_before_launch(self) -> None:
        runner = ExternalCliRunner("unused")
        tensor = torch.ones(2)
        with patch("kernprobe.runners.subprocess.run") as launch:
            with self.assertRaisesRegex(ValueError, "at most one input tensor"):
                runner.run([tensor, tensor])
            with self.assertRaisesRegex(ValueError, "does not support bfloat16"):
                runner.run([tensor.to(torch.bfloat16)])
            launch.assert_not_called()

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

    def test_external_cli_rejects_nonfinite_metadata_from_file_or_stdout(self) -> None:
        for source in ("file", "stdout"):
            for value in ("NaN", "Infinity", "-Infinity", "1e999"):
                with self.subTest(source=source, value=value):
                    raw = '{"samples_us":[1,2],"extra":' + value + "}"

                    def run(args, **kwargs):
                        if source == "file":
                            Path(args[args.index("--json") + 1]).write_text(raw, encoding="utf-8")
                        return subprocess.CompletedProcess(args, 0, raw if source == "stdout" else "", "")

                    with patch("kernprobe.runners.subprocess.run", side_effect=run):
                        with self.assertRaisesRegex(ValueError, "Non-finite JSON"):
                            ExternalCliRunner("unused").run()


if __name__ == "__main__":
    unittest.main()
