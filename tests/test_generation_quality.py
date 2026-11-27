import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from kernprobe.cli import main
from kernprobe.quality import evaluate_quality
from kernprobe.receipt import diff_receipts


class TestReceipts(unittest.TestCase):
    def test_receipt_cli_captures_provenance_and_pins_a_shorter_run(self):
        uuid = "00000000-0000-4000-8000-000000000001"
        metadata = {
            "git_commit": "abc1234", "build": {"backend": "cuda"}, "device_uuid": f"GPU-{uuid}",
            "template": "chatml", "sampling": {"temperature": 0}, "seed": 42,
        }
        base = {"prompt_ids": [1, 2], "generated_ids": [10, 11, 12, 13]}
        target = {"prompt_ids": [1, 2], "generated_ids": [10, 11]}
        with tempfile.TemporaryDirectory() as directory:
            model, meta, run, a, b, report = (
                Path(directory) / name for name in ("test.gguf", "meta.json", "run.json", "a.json", "b.json", "diff.json")
            )
            model.write_bytes(b"weights")
            run.write_text(json.dumps({"unfused": base, "fused": target}), encoding="utf-8")
            for key, output, seed in (("unfused", a, 42), ("fused", b, 43)):
                meta.write_text(json.dumps(metadata | {"seed": seed}), encoding="utf-8")
                self.assertEqual(main([
                    "receipt", "--model", str(model), "--run", str(run), "--run-key", key,
                    "--metadata", str(meta), "--out", str(output),
                ]), 0)
            receipt = json.loads(a.read_text(encoding="utf-8"))
            self.assertEqual(receipt["model_sha256"], hashlib.sha256(b"weights").hexdigest())
            self.assertEqual({key: receipt[key] for key in metadata}, metadata | {"device_uuid": uuid})
            self.assertEqual(receipt["prompt_token_ids"], base["prompt_ids"])
            self.assertEqual(receipt["committed_token_ids"], base["generated_ids"])
            self.assertEqual(main([
                "receipt-diff", "--base", str(a), "--target", str(b), "--context", "1",
                "--fail-on-mismatch", "--out", str(report),
            ]), 1)
            result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["metadata_differences"], {"seed": {"base": 42, "target": 43}})
        self.assertEqual(result["first_token_divergence"], {
            "sequence": "committed", "index": 2, "base_token_id": 12, "target_token_id": None,
            "context_start": 1, "base_context": [11, 12, 13], "target_context": [11],
        })

    def test_prompt_divergence_takes_precedence_over_generation(self):
        base = {"prompt_ids": [1, 2, 3], "generated_ids": [4]}
        target = {"prompt_ids": [1, 9, 3], "generated_ids": [5]}
        result = diff_receipts(base, target, context=0)
        self.assertFalse(result["tokens_match"])
        self.assertEqual(result["first_token_divergence"], {
            "sequence": "prompt", "index": 1, "base_token_id": 2, "target_token_id": 9,
            "context_start": 1, "base_context": [2], "target_context": [9],
        })
        self.assertTrue(diff_receipts(base, base)["tokens_match"])


def _capture(*rows):
    return {
        "token_ids": [0, 1, 0, 1, 0],
        "rows": [{"position": position, "phase": phase, "logits": logits} for position, phase, logits in rows],
    }


class TestQuality(unittest.TestCase):
    def test_paired_metrics_and_cli_gate(self):
        log3 = math.log(3)
        base = _capture(
            (1, "prefill", [0, log3]), (2, "prefill", [log3, 0]),
            (3, "decode", [0, log3]), (4, "decode", [0.05, 0]),
        )
        target = _capture(
            (4, "verify", [0, 0.05]), (3, "decode", [0, log3]),
            (2, "prefill", [1000 + log3, 1000]), (1, "prefill", [1000, 1000]),
        )
        result = evaluate_quality(base, target)
        prefill, decode, verify = (result["buckets"][phase] for phase in ("prefill", "decode", "verify"))
        kld = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
        self.assertAlmostEqual(prefill["mean_kld"], kld / 2)
        self.assertAlmostEqual(prefill["p95_kld"], 0.95 * kld)
        self.assertAlmostEqual(prefill["max_kld"], kld)
        self.assertAlmostEqual(prefill["ppl_delta"], math.sqrt(2 * 4 / 3) - 4 / 3)
        self.assertEqual(prefill["top1_match_rate"], 0.5)
        self.assertEqual(decode["top1_match_rate"], 1)
        self.assertEqual(verify["near_tie_mismatch_count"], 1)
        first = verify["first_top1_mismatch"]
        self.assertEqual((first["position"], first["base_phase"], first["base_top1_id"], first["target_top1_id"]),
                         (4, "decode", 0, 1))
        self.assertAlmostEqual(first["target_margin"], 0.05)

        with tempfile.TemporaryDirectory() as directory:
            a, b, out = (Path(directory) / name for name in ("a.json", "b.json", "quality.json"))
            for path, capture in ((a, base), (b, target)):
                path.write_text(json.dumps(capture), encoding="utf-8")
            args = ["quality-diff", "--base", str(a), "--target", str(b), "--out", str(out)]
            self.assertEqual(main([*args, "--max-kld", "0.12"]), 1)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), result)
            self.assertEqual(main([*args, "--max-kld", "0.14"]), 0)
            b.write_text(json.dumps(target | {"token_ids": [1, 1, 0, 1, 0]}), encoding="utf-8")
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(args), 2)
            self.assertIn("identical token_ids", err.getvalue())

    def test_rejects_incomparable_captures(self):
        base = _capture((1, "prefill", [1, 0]))
        for target, error in (
            (_capture((2, "prefill", [1, 0])), "same positions"),
            (_capture((1, "decode", [1, 0])), "Prefill can only pair"),
            (_capture((1, "prefill", [1, 0, 0])), "Vocabulary size mismatch"),
            (_capture((1, "prefill", [1, math.nan])), "finite numbers"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                evaluate_quality(base, target)
