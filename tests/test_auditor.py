"""Tests for FP64 differential auditor across dtypes and auto-shrinking reproducer."""

import unittest
from unittest.mock import patch

import torch

from kernprobe.auditor import (
    AuditThresholds,
    audit_tensors,
    decode_fp4_e2m1,
    emit_repro_script,
    shrink_failing_inputs,
)


class TestAuditor(unittest.TestCase):
    def test_multidtype_metrics_and_coords(self) -> None:
        ref = torch.linspace(-2.0, 2.0, 13 * 71, dtype=torch.float64).reshape(13, 71)
        for dtype in (torch.float16, torch.bfloat16):
            tgt = ref.to(dtype)
            res = audit_tensors(tgt, ref)
            self.assertTrue(res["passed"], res)
            self.assertGreater(res["sqnr_db"], 40.0)
            self.assertGreater(res["cosine_similarity"], 0.9999)
            self.assertIn("p99", res["ulp"])

        # Inject single bad error at exact coordinate [5, 37]
        bad = ref.to(torch.float16)
        bad[5, 37] = 999.0
        res_bad = audit_tensors(bad, ref)
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["max_error_coords"], [5, 37])

    def test_fp8_and_fp4_audit(self) -> None:
        ref = torch.tensor([[0.5, 1.0, -1.5, 3.0], [2.0, -4.0, 6.0, 0.0]], dtype=torch.float64)
        codes = torch.tensor([[1, 2, 11, 5], [4, 14, 7, 0]], dtype=torch.uint8)
        fp4_decoded = decode_fp4_e2m1(codes)
        res_fp4 = audit_tensors(fp4_decoded, ref, target_dtype_label="fp4")
        self.assertTrue(res_fp4["passed"])
        self.assertEqual(res_fp4["max_abs"], 0.0)

        if hasattr(torch, "float8_e4m3fn"):
            fp8 = ref.to(torch.float8_e4m3fn)
            res_fp8 = audit_tensors(fp8, ref, thresholds=AuditThresholds(rel_l2=0.05, min_sqnr_db=20.0))
            self.assertTrue(res_fp8["passed"])

    def test_auto_shrink_and_repro(self) -> None:
        x = torch.randn((32, 64), dtype=torch.float32)

        def _fails_if_cols_gt_3(cands: tuple[torch.Tensor, ...]) -> bool:
            return cands[0].shape[0] >= 2 and cands[0].shape[1] >= 4

        shrunk = shrink_failing_inputs(_fails_if_cols_gt_3, [x], min_dim=1)
        self.assertEqual(tuple(shrunk[0].shape), (1, 4) if _fails_if_cols_gt_3((x[:1, :4],)) else (2, 4))
        script = emit_repro_script("test_case", shrunk, "pkg.mod:target", "pkg.mod:ref")
        self.assertIn("torch.float32", script)
        self.assertIn("pkg.mod:target", script)

    def test_repro_executes_with_nonfinite_inputs(self) -> None:
        tensor = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.5])
        script = emit_repro_script("nonfinite", [tensor], "pkg.mod:target")
        received = []
        with patch("torch.cuda.is_available", return_value=False), patch(
            "kernprobe.runners.load_callable", return_value=received.append,
        ):
            exec(compile(script, "<generated repro>", "exec"), {"__name__": "__main__"})
        actual, = received
        torch.testing.assert_close(actual, tensor, equal_nan=True)

    def test_repro_preserves_large_strided_special_values_and_int64_bits(self) -> None:
        floats = torch.zeros(160, dtype=torch.float64)[::2]
        floats[:4] = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0], dtype=torch.float64)
        floats.view(torch.int64)[0] = 0x7FF8000000000001
        integers = torch.tensor([2**63 - 1, -(2**63) + 3], dtype=torch.int64)
        received = []
        script = emit_repro_script("wide", [floats, integers], "pkg.mod:target")
        with patch("torch.cuda.is_available", return_value=False), patch(
            "kernprobe.runners.load_callable", return_value=lambda *values: received.extend(values),
        ):
            exec(compile(script, "<generated repro>", "exec"), {"__name__": "__main__"})
        actual, actual_ints = received
        self.assertEqual(actual.stride(), floats.stride())
        self.assertTrue(torch.equal(actual.view(torch.int64), floats.view(torch.int64)))
        self.assertTrue(torch.equal(actual_ints, integers))

    def test_repro_preserves_the_original_fp64_reference_inputs(self) -> None:
        reference = torch.tensor([1 + 2**-45], dtype=torch.float64).expand(70)
        rounded = reference.to(torch.float32)
        inputs = []

        def reference_fn(values):
            inputs.append(values)
            return torch.ones(1, dtype=torch.float64)

        script = emit_repro_script("reference", [rounded], "pkg.mod:target", "pkg.mod:ref", reference_inputs=[reference])
        with patch("torch.cuda.is_available", return_value=False), patch(
            "kernprobe.runners.load_callable", side_effect=[reference_fn, lambda _: torch.ones(1)],
        ):
            exec(compile(script, "<generated repro>", "exec"), {"__name__": "__main__"})
        actual, = inputs
        self.assertEqual(actual.stride(), reference.stride())
        self.assertTrue(torch.equal(actual, reference))

    def test_cli_audit_identity_and_subnormals(self) -> None:
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "audit_identity.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "kernprobe",
                    "audit",
                    "--target",
                    "kernprobe.selftest.torch_faults:torch_clean_identity",
                    "--reference",
                    "kernprobe.selftest.torch_faults:torch_clean_identity",
                    "--dtype",
                    "fp16",
                    "--check-graph",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["failed"], 0)
            sub_entry = next(b for b in report["benchmarks"] if b["id"] == "extreme_subnormals")
            self.assertEqual(sub_entry["status"], "pass")
            self.assertEqual(sub_entry["numerical_audit"]["max_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
