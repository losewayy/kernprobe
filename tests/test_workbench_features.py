"""Coverage for the engine audit, operator Roofline and history workbench."""

import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from kernprobe.engine_audit import compare_layer_traces
from kernprobe.mcp import handle_jsonrpc_message
from kernprobe.roofline import attribute_ops_roofline
from kernprobe.webui import UiConfig, create_server


PROFILE = {
    "schema_version": "device_profile.v1",
    "measured_hbm_bw_gbps": 1000, "measured_fp16_tc_tflops": 100,
    "measured_int8_tc_tflops": 200, "launch_floor_us": 2,
}
TRACE = {
    "model": "tiny", "mode": "decode", "total_ms": 100,
    "ops": [
        {"name": "pointwise", "kind": "elementwise", "calls": 10, "total_ms": 0.01, "bytes": 1024, "flops": 256},
        {"name": "gemm_int8", "kind": "gemm", "calls": 10, "total_ms": 20, "bytes": 2_000_000_000, "flops": 1_200_000_000_000},
        {"name": "gemv", "kind": "gemv", "calls": 10, "total_ms": 50, "bytes": 20_000_000_000, "flops": 40_000_000_000},
    ],
}


class WorkbenchTests(unittest.TestCase):
    def test_chat_compare_returns_llama_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = directory / "test.gguf"
            model.touch()
            profile = directory / "device_profile.json"
            profile.write_text(json.dumps(PROFILE), encoding="utf-8")
            cfg = UiConfig(directory, fusionrt_exe=Path("fusionrt.exe"), llama_completion_exe=Path("llama-completion.exe"))
            server, _ = create_server(cfg, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/chat-compare",
                data=json.dumps({"model_path": str(model), "prompt": "Hello"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            timings = (
                "common_perf_print: prompt eval time = 10.0 ms / 8 tokens (1.25 ms per token, 800.00 tokens per second)\n"
                "common_perf_print:        eval time = 20.0 ms / 4 runs (5.00 ms per token, 200.00 tokens per second)\n"
            )
            try:
                with patch("kernprobe.webui.subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 0, "output_text: Hello\n", ""),
                    subprocess.CompletedProcess([], 0, "Hello\n", timings),
                ]) as run, urlopen(request, timeout=5) as response:
                    metrics = json.load(response)["llama"]["metrics"]
                    args = run.call_args_list[0].args[0]
                    self.assertEqual(args[args.index("--profile") + 1], str(profile))
                self.assertEqual(metrics["prefill_tok/s"], 800.0)
                self.assertEqual(metrics["decode_tok/s"], 200.0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_first_diverging_layer(self) -> None:
        head = {"layer": 0, "op": "embed"}
        attn = {"layer": 1, "op": "attention", "sample": [3, 4], "norm_l2": 5}
        base = {"layers": [head, attn]}
        self.assertIsNone(compare_layer_traces(base, base)["first_diverging_layer"])
        target = {"layers": [head, {**attn, "sample": [3, 5], "norm_l2": 6}]}
        first = compare_layer_traces(base, target)["first_diverging_layer"]
        self.assertEqual((first["index"], first["layer"], first["op"]), (1, 1, "attention"))
        self.assertEqual(first["sample_max_abs"], 1)
        self.assertAlmostEqual(first["sample_rel_l2"], 0.2)
        self.assertAlmostEqual(first["norm_rel_diff"], 0.2)

    def test_roofline_bottlenecks_and_projection(self) -> None:
        bandwidth, compute, launch = attribute_ops_roofline(PROFILE, TRACE)["ops"]
        self.assertEqual([op["bottleneck"] for op in (bandwidth, compute, launch)], ["bandwidth", "compute", "launch"])
        self.assertAlmostEqual(bandwidth["ceiling_pct"], 40)
        self.assertAlmostEqual(bandwidth["projected_e2e_gain_pct"], (1 / 0.75 - 1) * 100)
        self.assertAlmostEqual(compute["ceiling_pct"], 30)
        self.assertEqual(launch["avg_us"], 1)

    def test_roofline_memory_tiers_use_empirical_l2_boundary(self) -> None:
        cliff = 10_000_000
        trace = {"total_ms": 10, "ops": [
            {"name": name, "kind": "gemv", "calls": 10, "total_ms": 5, "bytes": size * 10, "flops": 0}
            for name, size in (("fits", cliff), ("exceeds", cliff + 1))
        ]}
        for bandwidth_key in ("measured_l2_bw_gbps", "l2_read_gbps"):
            with self.subTest(bandwidth_key=bandwidth_key):
                profile = {**PROFILE, "empirical_l2_bytes": cliff, bandwidth_key: 2000}
                fits, exceeds = attribute_ops_roofline(profile, trace)["ops"]
                self.assertEqual(fits["memory_tier"], "l2_candidate")
                self.assertAlmostEqual(fits["hbm_bandwidth_pct"], 2)
                self.assertAlmostEqual(fits["l2_bandwidth_pct"], 1)
                self.assertIn("hardware counters", fits["estimate_note"])
                self.assertEqual(exceeds["memory_tier"], "hbm")
                self.assertGreater(exceeds["hbm_bandwidth_pct"], 2)
                self.assertIsNone(exceeds["l2_bandwidth_pct"])

    def test_roofline_without_complete_l2_calibration_uses_hbm(self) -> None:
        for partial in ({}, {"empirical_l2_bytes": 10_000_000}, {"l2_read_gbps": 2000}):
            with self.subTest(partial=partial):
                bandwidth, _, launch = attribute_ops_roofline({**PROFILE, **partial}, TRACE)["ops"]
                self.assertEqual(launch["memory_tier"], "hbm")
                self.assertIsNone(launch["l2_bandwidth_pct"])
                self.assertAlmostEqual(bandwidth["hbm_bandwidth_pct"], 40)

    def test_history_and_roofline_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def write(name: str, payload: dict) -> None:
                (directory / name).write_text(json.dumps(payload), encoding="utf-8")

            write("device_profile.json", PROFILE)
            write("fusionrt_ops_trace.json", TRACE)
            server, _ = create_server(UiConfig(data_dir=directory), port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def request(path: str, data: dict | None = None) -> dict:
                req = Request(
                    f"http://127.0.0.1:{server.server_port}/api/{path}",
                    data=json.dumps(data).encode() if data is not None else None,
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=5) as response:
                    return json.load(response)

            try:
                snapshots = []
                for label, latency in (("before", 10), ("after", 12)):
                    write("fusionrt_bench.json", {"benchmarks": [{"id": "gemv", "timing": {"median": latency, "unit": "us"}}]})
                    snapshots.append(request("history/save", {"label": label})["id"])
                self.assertEqual([item["label"] for item in request("history")["snapshots"]], ["after", "before"])
                delta = request(f"history/diff?base={snapshots[0]}&target={snapshots[1]}")["deltas"][0]
                self.assertEqual((delta["status"], delta["regression_pct"]), ("regression", 20))
                self.assertEqual(request("profile"), PROFILE)
                self.assertEqual(request("roofline")["ops"][0]["name"], "gemv")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_mcp_roofline_attribution(self) -> None:
        response = handle_jsonrpc_message(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "roofline_attribution", "arguments": {"hw_profile": PROFILE, "ops_trace": TRACE}},
        }))
        markdown, payload = response["result"]["content"]
        self.assertIn("Per-op Roofline", markdown["text"])
        self.assertEqual(json.loads(payload["text"])["ops"][0]["bottleneck"], "bandwidth")
