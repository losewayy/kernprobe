"""Differential operator unit tests and CLI contract tests with independent CPU targets."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from torch.nn import functional as F

from kernprobe.cli import main
from kernprobe.operator_cases import attention_cases, linear_cases
from kernprobe.operator_verify import PrecisionGate, verify_attention, verify_packed_linear


def _attention(q, k, v, *, qk_mode, scale):
    if qk_mode == "int8_qk":
        def quant(t):
            t = t.float()
            step = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127
            return (t / step).round() * step

        q, k = quant(q), quant(k)
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale).to(v.dtype)


class TestPackedLinear(unittest.TestCase):
    def test_strict_native_output_rejects_wrong_dtype_or_device(self):
        x = torch.ones(1, 2, dtype=torch.float16)
        weight = torch.eye(2)
        result = verify_packed_linear(lambda *args: x, x, None, weight, storage_format="Q4_K", strict_output=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["target_device"], "cpu")
        for wrong, check in ((x.float(), "dtype"), (torch.empty_like(x, device="meta"), "device")):
            with self.subTest(check=check), self.assertRaisesRegex(ValueError, f"Output {check} mismatch"):
                verify_packed_linear(lambda *args: wrong, x, None, weight, storage_format="Q4_K", strict_output=True)

        def changes_input(tensor, *_):
            tensor.data = tensor.float()
            return tensor

        with self.assertRaisesRegex(ValueError, "Output dtype mismatch"):
            verify_packed_linear(changes_input, x, None, weight, storage_format="Q4_K", strict_output=True)

    def test_reference_honors_bias_leading_dimensions_and_packed_argument(self):
        x = torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
        dense = torch.tensor([[2.0, -1.0, 0.0], [-2.0, 0.0, 1.0]])
        bias = torch.tensor([1.0, -3.0])
        packed = object()

        def target(a, weight, b):
            self.assertIs(weight, packed)
            self.assertIs(b, bias)
            return F.linear(a.float(), dense, b)

        for fmt in ("Q4_K", "Q4_KA", "Q5_KA", "Q6_K", "NVFP4"):
            with self.subTest(fmt=fmt):
                result = verify_packed_linear(target, x, packed, dense, storage_format=fmt, bias=bias)
                self.assertTrue(result["passed"])
                self.assertEqual(result["shape"], [2, 2, 2])
                self.assertEqual(result["metrics"]["snr_state"], "exact")
                self.assertIsNone(result["metrics"]["snr_db"])
                json.dumps(result, allow_nan=False)

    def test_all_metrics_and_worst_element(self):
        x = torch.tensor([[3.0, 4.0]])
        result = verify_packed_linear(lambda *args: torch.tensor([[3.0, 5.0]]), x, None, torch.eye(2), storage_format="Q4_K")
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["metrics"]["rel_l2"], 0.2)
        self.assertEqual(result["metrics"]["max_abs"], 1.0)
        self.assertAlmostEqual(result["metrics"]["cosine"], 29 / (5 * math.sqrt(34)))
        self.assertAlmostEqual(result["metrics"]["snr_db"], 20 * math.log10(5))
        self.assertEqual(result["worst_element"], {"coords": [0, 1], "reference": 4, "target": 5, "abs_error": 1})
        self.assertEqual(result["failed_checks"], ["rel_l2", "max_abs", "cosine", "snr_db"])
        custom = PrecisionGate(0.25, 0.2, 0.98, 10)
        self.assertEqual(verify_packed_linear(lambda *args: torch.tensor([[3.0, 5.0]]), x, None, torch.eye(2),
                                              storage_format="Q4_K", gate=custom)["failed_checks"], ["max_abs"])

    def test_precision_tiers_nonfinite_and_zero_reference(self):
        x = torch.ones((1, 2))
        target = lambda *args: x * 1.08
        self.assertFalse(verify_packed_linear(target, x, None, torch.eye(2), storage_format="Q6_K")["passed"])
        self.assertTrue(verify_packed_linear(target, x, None, torch.eye(2), storage_format="NVFP4")["passed"])

        def check(out, weight):
            result = verify_packed_linear(lambda *args: out, x, None, weight, storage_format="Q4_K")
            json.dumps(result, allow_nan=False)
            return result

        zero = check(x, torch.zeros(2, 2))
        self.assertFalse(zero["passed"])
        self.assertIsNone(zero["metrics"]["rel_l2"])
        self.assertEqual(zero["metrics"]["snr_state"], "zero_reference")
        nonfinite = check(torch.tensor([[1.0, float("nan")]]), torch.tensor([[1.0, 0.0], [float("inf"), 0.0]]))
        self.assertEqual(nonfinite["failed_checks"], ["nonfinite"])
        self.assertEqual(nonfinite["nonfinite"], {"target": 1, "reference": 1})
        self.assertEqual(nonfinite["worst_element"]["coords"], [0, 1])
        with self.assertRaisesRegex(ValueError, "Output shape"):
            check(torch.ones(2), torch.eye(2))
        with self.assertRaisesRegex(ValueError, "decoded FP32"):
            check(x, torch.eye(2).half())


class TestAttention(unittest.TestCase):
    def test_strict_attention_output_rejects_wrong_dtype(self):
        q = torch.ones(1, 1, 2, 4, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "Output dtype mismatch"):
            verify_attention(lambda *args, **kwargs: q.float(), q, q, q, strict_output=True)

    def test_tail_participates_in_every_query_for_rectangular_strided_inputs(self):
        for length in (73, 513, 4097):
            for dim, dtype in ((64, torch.float16), (128, torch.bfloat16)):
                with self.subTest(length=length, dim=dim):
                    # Equal logits give weight 1/Lkv to the last value, including the first query.
                    q = torch.zeros(1, 3, 2, dim, dtype=dtype).transpose(1, 2)
                    k = torch.zeros(1, length, 2, dim, dtype=dtype).transpose(1, 2)
                    v = torch.zeros_like(k)
                    v[..., -1, -1] = 1
                    result = verify_attention(_attention, q, k, v, scale=0.75, query_block_size=2)
                    self.assertTrue(result["passed"], result)
                    self.assertEqual(result["shape"], [1, 2, 3, dim])

                    def drops_tail(a, b, c, **kwargs):
                        return _attention(a, b[..., :-1, :], c[..., :-1, :], **kwargs)

                    result = verify_attention(drops_tail, q, k, v, query_block_size=1)
                    self.assertFalse(result["passed"])
                    self.assertEqual(result["worst_element"]["coords"], [0, 0, 0, dim - 1])
                    self.assertAlmostEqual(result["worst_element"]["reference"], 1 / length)

    def test_int8_qk_is_measured_against_unquantized_qk_and_scale_is_forwarded(self):
        rng = torch.Generator().manual_seed(107)
        q, k, v = [torch.randn(1, 2, length, 64, generator=rng).half() for length in (5, 73, 73)]
        result = verify_attention(_attention, q, k, v, qk_mode="int8_qk", scale=0.13, query_block_size=3)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["precision_tier"], "int8_qk")
        self.assertGreater(result["metrics"]["rel_l2"], 0.001)
        ignores_scale = lambda a, b, c, **kw: _attention(a, b, c, qk_mode=kw["qk_mode"], scale=None)
        self.assertFalse(verify_attention(ignores_scale, q, k, v, scale=0.33)["passed"])
        with self.assertRaisesRegex(ValueError, "scale"):
            verify_attention(_attention, q, k, v, scale=math.nan)
        with self.assertRaisesRegex(ValueError, "matching"):
            verify_attention(_attention, q, k, v[..., :-1, :])


class TestOperatorCLI(unittest.TestCase):
    def test_default_matrix(self):
        linears = linear_cases()
        self.assertEqual(len(linears), 20)
        self.assertEqual({(case.dtype, case.rows, case.bias) for case in linears if case.storage_format == "Q5_KA"},
                         {("fp16", 1, True), ("fp16", 17, True), ("bf16", 1, True), ("bf16", 17, True)})
        cases = attention_cases()
        self.assertEqual(len(cases), 24)
        self.assertEqual({c.query_len for c in cases}, {73, 513, 4097})
        self.assertEqual({c.head_dim for c in cases}, {64, 128})
        self.assertEqual({c.qk_mode for c in cases}, {"native", "int8_qk"})

    def test_attention_cli_json_stdout_and_file_with_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "op.py"
            target.write_text(
                "import torch\nfrom torch.nn.functional import scaled_dot_product_attention\n"
                "def run(q,k,v,*,qk_mode,scale):\n"
                "    print('target diagnostics')\n"
                "    assert not q.is_contiguous()\n"
                "    return scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale).to(v.dtype)\n"
                "def bad(q,k,v,*,qk_mode,scale):\n    return torch.zeros_like(q)\n", encoding="utf-8")
            out = Path(tmp) / "report.json"
            args = ["verify-ops", "attention", "--device", "cpu", "--seq-len", "3", "--kv-len", "73", "--layout", "blhd",
                    "--head-dim", "64", "--dtype", "fp16", "--qk-mode", "native", "--out", str(out), "--json"]
            for fn, code in (("run", 0), ("bad", 1)):
                with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(main([*args, "--target", f"{target}:{fn}"]), code, stderr.getvalue())
                result = json.loads(stdout.getvalue())
                self.assertEqual(result, json.loads(out.read_text(encoding="utf-8")))
                self.assertEqual(result["schema_version"], "operator_verification.v1")
                self.assertEqual(result["summary"]["passed"], code == 0)
                self.assertIn(f"{1 - code}/1 passed", stderr.getvalue())
                if code:
                    self.assertIn("worst=", stderr.getvalue())
                else:
                    self.assertIn("target diagnostics", stderr.getvalue())

    def test_linear_cli_case_errors_fail_without_hiding_other_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.py"
            adapter.write_text(
                "import torch\nfrom torch.nn.functional import linear\nfrom kernprobe.operator_cases import PackedFixture\n"
                "def prepare(case, device, seed):\n"
                "    if case.rows == 1:\n        raise RuntimeError('missing kernel')\n"
                "    w = torch.ones(case.out_features, case.in_features)\n"
                "    return PackedFixture(w, w, lambda x, w, b: linear(x.float(), w, b).to(x.dtype))\n"
                "def wrong_dtype(case, device, seed):\n"
                "    w = torch.ones(case.out_features, case.in_features)\n"
                "    return PackedFixture(w, w, lambda x, w, b: linear(x.float(), w, b))\n", encoding="utf-8")
            args = ["verify-ops", "linear", "--adapter", f"{adapter}:prepare", "--format", "Q4_KA", "--dtype", "bf16",
                    "--device", "cpu", "--in-features", "256", "--out-features", "3", "--no-bias", "--json"]
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 1)
                self.assertEqual([c["status"] for c in json.loads(stdout.getvalue())["cases"]], ["error", "pass"])
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main([*args, "--adapter", f"{adapter}:wrong_dtype", "--rows", "17"]), 1)
                [case] = json.loads(stdout.getvalue())["cases"]
                self.assertIn("Output dtype mismatch", case["error"]["message"])
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main([*args, "--in-features", "255"]), 2)
                self.assertIn("multiple of 256", json.loads(stdout.getvalue())["error"]["message"])
