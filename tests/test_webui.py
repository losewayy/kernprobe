"""Tests for the unified kernprobe WebUI backend and static frontend."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from kernprobe.webui import (
    UiConfig,
    UiState,
    create_server,
    discover_public_models,
    parse_fusionrt_bench_model_output,
    parse_fusionrt_run_output,
    parse_llama_bench_output,
)


class WebUiParserTests(unittest.TestCase):
    def test_parse_fusionrt_bench_model_output(self) -> None:
        stdout = (
            "model=test.gguf backend=cuda graph=true reps=3\n"
            "pp128 median=19842.10 tok/s mean=19750.00 tok/s\n"
            "tg64 median=559.72 tok/s mean=555.00 tok/s\n"
            "tg32 median=unavailable\n"
        )
        self.assertEqual(parse_fusionrt_bench_model_output(stdout),
                         {"pp128": 19842.10, "tg64": 559.72, "graph": True, "reps": 3})

    def test_speed_race_records_reported_graph_and_workload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "test.gguf"
            model.touch()
            state = UiState(UiConfig(root, fusionrt_exe=Path("fusionrt")))
            bench = subprocess.CompletedProcess([], 0, (
                "model=test.gguf backend=cuda graph=false reps=2\n"
                "pp128 median=123.0 tok/s\ntg64 median=45.0 tok/s\n"
            ), "")
            reference = subprocess.CompletedProcess([], 0, (
                "prompt_toks=105 gen_toks=61 graph=false decode_tok/s=32 prefill_tok/s=99\n"
                "output_text: test\n"
            ), "")
            with patch("kernprobe.webui.subprocess.run", side_effect=[bench, reference, reference]):
                first, *others = state.speed_race_sync(str(model))["runs"]
            self.assertEqual((first["pp"], first["tg"], first["reps"], first["prompt_kind"], first["graph"]),
                             (128, 64, 2, "synthetic_tokens", False))
            self.assertEqual((others[0]["pp"], others[0]["tg"], others[0]["reps"], others[0]["prompt_kind"]),
                             (105, 61, 1, "natural_text"))

    @unittest.skipUnless(shutil.which("node"), "Node.js required for the frontend helper smoke test")
    def test_cache_curve_uses_selected_cuda_device(self) -> None:
        index = Path(__file__).resolve().parents[1] / "kernprobe" / "ui_static" / "index.html"
        html = index.read_text(encoding="utf-8")
        fn = re.search(r"  function cacheReadRows\(.*?\n  \}", html, re.S)
        self.assertIsNotNone(fn)
        rows = [
            {"id": f"cuda{i}.cache.read.4KB", "suite": "cache", "status": "pass"} for i in (0, 1)
        ] + [{"id": "cuda1.cache.read.16KB", "suite": "cache", "status": "skip"}]
        script = fn[0] + f"\nconsole.log(JSON.stringify(cacheReadRows({json.dumps(rows)}, 1)));"
        proc = subprocess.run(
            [shutil.which("node"), "-e", script], capture_output=True, text=True, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.assertEqual(json.loads(proc.stdout), [rows[1]])

    def test_discovery_excludes_named_and_renamed_projectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            models.mkdir()
            def string(value):
                return struct.pack("<Q", len(value)) + value
            for name, architecture in (("language.gguf", b"llama"), ("custom-name.gguf", b"clip"), ("mmproj-model.gguf", b"llama")):
                (models / name).write_bytes(
                    struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + string(b"general.architecture")
                    + struct.pack("<I", 8) + string(architecture)
                )
            self.assertEqual([item["name"] for item in discover_public_models(root)], ["language.gguf"])

    def test_parse_fusionrt_run_output(self) -> None:
        sample = (
            "prompt_toks=10 prefill_ms=12.4 prefill_tok/s=806.5 gen_toks=4 "
            "decode_ms=13.5 decode_tok/s=296.3\n"
            "output_ids: 11 22 33 44\n"
            "output_text: Hello GPU\nSecond line\n"
        )
        parsed = parse_fusionrt_run_output(sample)
        self.assertEqual(parsed["metrics"]["prompt_toks"], 10)
        self.assertEqual(parsed["metrics"]["gen_toks"], 4)
        self.assertAlmostEqual(parsed["metrics"]["decode_tok/s"], 296.3)
        self.assertEqual(parsed["output_ids"], [11, 22, 33, 44])
        self.assertEqual(parsed["output_text"], "Hello GPU\nSecond line")

    def test_parse_llama_bench_output(self) -> None:
        sample = (
            "| model | size | params | backend | threads | test | t/s |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| qwen3 0.6B Q4_0 | 364 MiB | 600 M | CUDA | 16 | pp128 | 19842.10 ± 42.0 |\n"
            "| qwen3 0.6B Q4_0 | 364 MiB | 600 M | CUDA | 99 | 16 | tg64 | 559.72 ± 3.1 |\n"
        )
        parsed = parse_llama_bench_output(sample)
        self.assertAlmostEqual(parsed["pp128"], 19842.10)
        self.assertAlmostEqual(parsed["tg64"], 559.72)


class WebUiServerTests(unittest.TestCase):
    def test_http_routes_and_static_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            models_dir = tmp_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            dummy_model = models_dir / "dummy-q4.gguf"
            dummy_model.write_bytes(b"GGUF" + b"\x00" * 16)
            (tmp_dir / "inferpeak.html").write_text("<html><body>raw</body></html>", encoding="utf-8")

            discovered = discover_public_models(tmp_dir)
            self.assertTrue(any(m["name"] == "dummy-q4.gguf" for m in discovered))

            cfg = UiConfig(data_dir=tmp_dir)
            server, _ = create_server(cfg, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("GPU 算子工作台", html)
                self.assertIn("/api/chat-compare", html)

                raw_html = urlopen(f"{base}/raw/inferpeak.html").read().decode("utf-8")
                self.assertIn("raw", raw_html)

                state = json.loads(urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertIn("hardware", state)
                self.assertIn("models", state)
                self.assertFalse(state["inferpeak"]["valid"])

                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"{base}/api/job/does_not_exist")
                self.assertEqual(ctx.exception.code, 404)

                req = Request(
                    f"{base}/api/chat-compare",
                    data=json.dumps({"prompt": "", "model_path": str(dummy_model)}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx2:
                    urlopen(req)
                self.assertEqual(ctx2.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
