"""Opt-in differential integration against built fusionrt/ComfyUI-FusionRT CUDA operators."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from kernprobe.cli import main


class TestNativeOperators(unittest.TestCase):
    def verify(self, *args) -> dict:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as stdout:
            out = Path(directory) / "report.json"
            status = main(["verify-ops", *args, "--device", "cuda:0", "--out", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(status, 0, stdout.getvalue() or report)
            return report

    @unittest.skipUnless(os.environ.get("KERNPROBE_TEST_COMFY_LINEAR") == "1", "set KERNPROBE_TEST_COMFY_LINEAR=1")
    def test_comfy_packed_linear_matrix(self):
        report = self.verify("linear")
        self.assertEqual(report["summary"], {"pass": 20, "fail": 0, "error": 0, "total": 20, "passed": True})
        self.assertEqual({c["parameters"]["storage_format"] for c in report["cases"]},
                         {"Q4_K", "Q4_KA", "Q5_KA", "Q6_K", "NVFP4"})
        self.assertEqual({c["precision_tier"] for c in report["cases"]}, {"packed_k", "nvfp4"})

    @unittest.skipUnless(os.environ.get("KERNPROBE_TEST_ATTENTION_LIBRARY"), "set KERNPROBE_TEST_ATTENTION_LIBRARY")
    def test_fusionrt_attention_matrix_and_strided_cross_attention(self):
        library = os.environ["KERNPROBE_TEST_ATTENTION_LIBRARY"]
        report = self.verify("attention", "--library", library)
        self.assertEqual(report["summary"], {"pass": 24, "fail": 0, "error": 0, "total": 24, "passed": True})
        self.assertEqual({c["precision_tier"] for c in report["cases"]}, {"fp16", "bf16", "int8_qk"})
        # Cross attention through the same ABI, with a real BLHD transpose, custom scale,
        # and non-default stream to catch stream forwarding or workspace lifetime mistakes.
        stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(stream):
            cross = self.verify("attention", "--library", library, "--seq-len", "73", "--kv-len", "513",
                                "--layout", "blhd", "--scale", "0.1", "--batch", "2")
        self.assertEqual(cross["summary"]["pass"], 8)
        for case in cross["cases"]:
            self.assertEqual(case["shape"], [2, 2, 73, case["parameters"]["head_dim"]])
