"""Tests for the unified kernprobe WebUI backend and static frontend."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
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
            models = root / "models"
            models.mkdir()
            model = models / "test.gguf"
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
            outside_model = tmp_dir / "outside.gguf"
            outside_model.touch()
            (tmp_dir / "inferpeak.json").write_text(json.dumps({
                "hardware": {"nvml_telemetry": {"temp_c_start": "<artifact-text>"}},
                "summary": {"total_cases": "<invalid-counter>"},
            }), encoding="utf-8")

            discovered = discover_public_models(tmp_dir)
            self.assertTrue(any(m["name"] == "dummy-q4.gguf" for m in discovered))

            cfg = UiConfig(data_dir=tmp_dir, fusionrt_exe=Path("fusionrt"))
            with patch("kernprobe.webui._REQUEST_TIMEOUT_S", 0.2):
                server, _ = create_server(cfg, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("GPU 算子工作台", html)
                self.assertIn("/api/chat-compare", html)
                token = re.search(r'const REQUEST_TOKEN = "([\w-]+)"', html)[1]
                self.assertNotIn("__KERNPROBE_REQUEST_TOKEN__", html)
                headers = {"Content-Type": "application/json", "X-Kernprobe-Token": token, "Origin": base}

                with urlopen(f"{base}/raw/inferpeak.html") as raw:
                    self.assertIn("raw", raw.read().decode("utf-8"))
                    self.assertEqual(raw.headers["Content-Security-Policy"], "sandbox allow-scripts")

                state = json.loads(urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertIn("hardware", state)
                self.assertIn("models", state)
                self.assertFalse(state["inferpeak"]["valid"])
                self.assertIsNone(state["inferpeak"]["report"])

                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"{base}/api/job/does_not_exist")
                self.assertEqual(ctx.exception.code, 404)

                req = Request(
                    f"{base}/api/chat-compare",
                    data=json.dumps({"prompt": "", "model_path": str(dummy_model)}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx2:
                    urlopen(req)
                self.assertEqual(ctx2.exception.code, 400)

                def expect_rejection(path, data, sent_headers, status):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(f"{base}/api/{path}", data=data, headers=sent_headers), timeout=5)
                    self.assertEqual(error.exception.code, status)
                    return json.load(error.exception)["error"]

                for overrides, status in (
                    ({"Origin": "http://localhost"}, 403),
                    ({"Origin": base.replace("127.0.0.1", "localhost")}, 403),
                    ({"Host": "foreign.example"}, 403),
                    ({"Content-Type": "text/plain"}, 415),
                    ({"Content-Length": str(2**20 + 1)}, 413),
                ):
                    with self.subTest(headers=overrides):
                        expect_rejection("history/save", b'{"label":"blocked"}', headers | overrides, status)
                expect_rejection("history/save", b'{"label":"blocked"}', {"Content-Type": "application/json"}, 403)
                for value in (b"NaN", b"Infinity", b"-Infinity", b"1e999"):
                    error = expect_rejection("history/save", b'{"label":' + value + b"}", headers, 400)
                    self.assertIn("Non-finite JSON", error)
                for path in ("chat-compare", "speed-race"):
                    data = json.dumps({"prompt": "Hello", "model_path": str(models_dir / ".." / outside_model.name)})
                    error = expect_rejection(path, data.encode(), headers, 400)
                    self.assertIn("outside the configured model roots", error)

                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    connection.request("POST", "/api/history/save", b"{", headers | {"Content-Length": "20"})
                    self.assertEqual(connection.getresponse().status, 408)
                finally:
                    connection.close()
                req = Request(f"{base}/api/history/save", data=b'{"label":"same origin"}', headers=headers)
                with urlopen(req, timeout=5) as response:
                    self.assertEqual(response.status, 201)
                with urlopen(f"{base}/api/history", timeout=5) as response:
                    self.assertEqual([row["label"] for row in json.load(response)["snapshots"]], ["same origin"])
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2)

    def test_non_loopback_fails_closed_without_tls_and_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"KERNPROBE_UI_AUTH_TOKEN": ""}):
            cfg = UiConfig(Path(tmp))
            with self.assertRaisesRegex(ValueError, "require a bearer token"):
                create_server(cfg, host="0.0.0.0", port=0)
            for host in ("0.0.0.0", "127.0.0.1"):
                with self.assertRaisesRegex(ValueError, "--tls-cert and --tls-key"):
                    create_server(cfg, host=host, port=0, auth_token="fixture-token")

    @unittest.skipUnless(shutil.which("openssl"), "OpenSSL CLI needed to generate an ephemeral test certificate")
    def test_non_loopback_https_supports_browser_and_bearer_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            key, cert = directory / "key.pem", directory / "cert.pem"
            subprocess.run([
                shutil.which("openssl"), "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert),
            ], check=True, capture_output=True, timeout=20,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            context = ssl.create_default_context(cafile=cert)
            server, state = create_server(
                UiConfig(directory), host="0.0.0.0", port=0, auth_token="fixture-token", tls_cert=cert, tls_key=key,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"https://127.0.0.1:{server.server_port}"
                cleartext = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    cleartext.request("GET", "/")
                    with self.assertRaises((http.client.RemoteDisconnected, ConnectionResetError)):
                        cleartext.getresponse()
                finally:
                    cleartext.close()
                for headers in ({}, {"Authorization": "Bearer wrong"}):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(f"{base}/", headers=headers), timeout=5, context=context)
                    self.assertEqual(error.exception.code, 401)
                    self.assertIn('Basic realm="kernprobe"', error.exception.headers.get_all("WWW-Authenticate"))
                bearer = {"Authorization": "Bearer fixture-token"}
                basic = {"Authorization": "Basic " + base64.b64encode(b"kernprobe:fixture-token").decode("ascii")}
                for headers in (bearer, basic):
                    with urlopen(Request(f"{base}/", headers=headers), timeout=5, context=context) as response:
                        html = response.read().decode()
                        self.assertIn(state.request_token, html)
                        nonce = re.search(r'<script nonce="([\w-]+)">', html)[1]
                        self.assertIn(f"'nonce-{nonce}'", response.headers["Content-Security-Policy"])
                    with urlopen(Request(f"{base}/api/history", headers=headers), timeout=5, context=context) as response:
                        self.assertEqual(json.load(response), {"snapshots": []})
                write_headers = basic | {"Content-Type": "application/json", "Origin": base}
                url = f"{base}/api/history/save"
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url, headers=write_headers, data=b"{}"), timeout=5, context=context)
                self.assertEqual(error.exception.code, 403)
                write_headers["X-Kernprobe-Token"] = state.request_token
                with urlopen(Request(url, headers=write_headers, data=b'{"label":"remote"}'), timeout=5, context=context) as response:
                    self.assertEqual(response.status, 201)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_connection_cap_and_elapsed_ingress_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("kernprobe.webui._MAX_HTTP_HANDLERS", 1), patch("kernprobe.webui._REQUEST_TIMEOUT_S", 0.6):
                server, state = create_server(UiConfig(Path(tmp)), port=0)
            admitted = threading.Event()
            handle = server.process_request_thread

            def signal_admission(*args):
                admitted.set()
                handle(*args)

            with patch.object(server, "process_request_thread", side_effect=signal_admission):
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                address = ("127.0.0.1", server.server_port)
                try:
                    with socket.create_connection(address, timeout=2) as first:
                        self.assertTrue(admitted.wait(timeout=2))
                        first.sendall(b"GET / HTTP/1.1\r\n")
                        with socket.create_connection(address, timeout=2) as second:
                            self.assertEqual(second.recv(1), b"")
                        start = time.monotonic()
                        for _ in range(4):
                            time.sleep(0.12)
                            first.sendall(b"X-Test: pending\r\n")
                        try:
                            self.assertEqual(first.recv(1), b"")
                        except (ConnectionAbortedError, ConnectionResetError):
                            pass
                        self.assertLess(time.monotonic() - start, 0.95)
                    with socket.create_connection(address, timeout=2) as client:
                        client.sendall(b"POST /api/history/save HTTP/1.1\r\n")
                        time.sleep(0.42)
                        client.sendall(
                            f"Host: 127.0.0.1:{server.server_port}\r\nContent-Type: application/json\r\n"
                            f"X-Kernprobe-Token: {state.request_token}\r\nContent-Length: 20\r\n\r\n{{".encode()
                        )
                        started = time.monotonic()
                        with http.client.HTTPResponse(client) as response:
                            response.begin()
                            self.assertEqual(response.status, 408)
                        self.assertLess(time.monotonic() - started, 0.5)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

    def test_history_emits_null_for_unrepresentable_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = UiState(UiConfig(Path(tmp)))
            history = Path(tmp) / "history"
            history.mkdir()
            ids = ("a" * 32, "b" * 32)
            for snapshot_id, value in zip(ids, (5e-324, 1e308)):
                metric = {"value": value, "unit": "GB/s", "context": None, "higher_is_better": True}
                (history / f"{snapshot_id}.json").write_text(json.dumps({
                    "id": snapshot_id, "metrics": {"rate": metric},
                }), encoding="utf-8")
            delta, = state.diff_history(*ids)["deltas"]
            self.assertEqual(delta["status"], "improved")
            self.assertIsNone(delta["delta_pct"])
            self.assertIsNone(delta["speedup_pct"])
            json.dumps(delta, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
