import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernprobe.cli import main
from kernprobe.engine_audit import _passkey_result, build_passkey_prompt, compare_layer_traces, run_engine_diff
from kernprobe.roofline import attribute_ops_roofline, diff_ops_roofline, format_roofline_markdown
from kernprobe.runners import ExternalCliRunner


PROFILE = {
    "measured_hbm_bw_gbps": 1000, "measured_fp16_tc_tflops": 100, "measured_int8_tc_tflops": 200,
    "empirical_l2_bytes": 32 * 1024**2, "l2_read_gbps": 4000,
}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _op(name, kind, ms, *, calls=1, byte_count=4 * 1024**2, flops=0, **extra):
    return {"name": name, "kind": kind, "total_ms": ms, "calls": calls, "bytes": byte_count, "flops": flops, **extra}


def _trace(*ops):
    return {
        "model": "tiny.gguf", "mode": "prefill", "total_ms": sum(op["total_ms"] for op in ops), "ops": list(ops),
    }


class TestWave2Audits(unittest.TestCase):
    def test_roofline_uses_per_call_bytes_and_working_set_override(self):
        mib = 1024**2
        repeated = _op("small", "gemv", 3, calls=100, byte_count=400 * mib)
        explicit = {**repeated, "name": "large", "working_set_bytes": 64 * mib}
        result = attribute_ops_roofline(PROFILE, _trace(repeated, explicit))
        small, large = result["ops"]
        self.assertEqual(small["bytes_per_call"], 4 * mib)
        self.assertEqual(large["bytes_per_call"], 4 * mib)
        self.assertEqual(small["memory_tier"], "l2_candidate")
        self.assertEqual(large["memory_tier"], "hbm")
        self.assertIn("empirical_l2_bytes", small["estimate_note"])
        self.assertIn("| Bytes/call |", format_roofline_markdown(result))
        with self.assertRaisesRegex(ValueError, "Invalid calls"):
            attribute_ops_roofline(PROFILE, _trace({**repeated, "calls": 0}))

    def test_roofline_compute_ceiling_for_modern_op_kinds(self):
        cases = [
            ("LINEAR_MMQ", "project", "int8"),
            ("LINEAR", "project-q8_0", "int8"),
            ("LINEAR_GEMM_FP16", "project-q8_0", "fp16"),
            ("GQA_ATTN_BLOCK", "attn-q8_0", "fp16"),
            ("GDN_RECURRENT_BLOCK", "recurrent-q8_0", "fp16"),
        ]
        for kind, name, dtype in cases:
            with self.subTest(kind=kind, name=name):
                trace = _trace(_op(name, kind, 2, byte_count=100_000, flops=40_000_000_000))
                op, = attribute_ops_roofline(PROFILE, trace)["ops"]
                self.assertEqual(op["bottleneck"], "compute")
                self.assertEqual(op["compute_dtype"], dtype)
                self.assertEqual(op["ceiling_pct"], 10 if dtype == "int8" else 20)

    def test_roofline_bandwidth_ops_and_trace_local_projection(self):
        for kind, dtype in (("LINEAR_GEMV_INT8", "dp4a"), ("RMSNORM_Q8_1", "bandwidth"),
                            ("MOE_FFN_BLOCK", "mixed"), ("KV_FWHT", "transform"), ("HADAMARD", "transform")):
            with self.subTest(kind=kind):
                trace = _trace(_op("op", kind, 4, calls=128, byte_count=12_800_000_000,
                                   working_set_bytes=8 * 1024**2, flops=80_000_000_000))
                op, = attribute_ops_roofline(PROFILE, trace)["ops"]
                self.assertEqual((op["compute_dtype"], op["bottleneck"], op["memory_tier"]),
                                 (dtype, "bandwidth", "l2_candidate"))
                self.assertAlmostEqual(op["ceiling_pct"], 80)
                self.assertAlmostEqual(op["trace_local_gain_pct"], 0)
                self.assertNotIn("projected_e2e_gain_pct", op)
                trace["ops"][0]["working_set_bytes"] = 64 * 1024**2
                hbm, = attribute_ops_roofline(PROFILE, trace)["ops"]
                self.assertEqual((hbm["memory_tier"], hbm["ceiling_pct"]), ("hbm", 320))

        trace = _trace(_op("op", "RMSNORM_Q8_1", 4, byte_count=1_600_000_000))
        op, = attribute_ops_roofline(PROFILE, trace | {"e2e_ms": 10})["ops"]
        self.assertAlmostEqual(op["trace_local_gain_pct"], 100)
        self.assertAlmostEqual(op["projected_e2e_gain_pct"], 25)

    def test_roofline_checks_profile_and_benchmark_uuids(self):
        gpu0 = "00000000-0000-4000-8000-000000000001"
        gpu1 = "00000000-0000-4000-8000-000000000002"
        trace = _trace(_op("op", "gemv", 1)) | {"device_uuid": gpu1, "backend": "cuda", "device_index": 0}
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            attribute_ops_roofline(PROFILE | {"device_uuid": gpu0}, trace)
        benchmark = {"hardware": {"devices": [
            {"index": 0, "backend": "cuda", "device_uuid": gpu0},
            {"index": 1, "backend": "cuda", "device_uuid": gpu1},
        ]}, "benchmarks": [
            {"id": f"cuda{i}.cache.read.128MB", "device_index": i, "backend": "cuda", "suite": "cache",
             "shape": {"working_set_bytes": 128 * 1024**2}, "metrics": {"achieved_bandwidth_gbps": bw}}
            for i, bw in ((0, 100), (1, 200))
        ]}
        self.assertEqual(attribute_ops_roofline(benchmark, trace)["hardware"]["measured_hbm_bw_gbps"], 200)
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            attribute_ops_roofline(benchmark, trace | {"device_uuid": "00000000-0000-4000-8000-000000000003"})

    def test_roofline_diff_pairs_kernel_changes_and_orders_by_impact(self):
        base = _trace(_op("proj", "LINEAR", 15), _op("norm", "rmsnorm", 2), _op("removed", "norm", 1))
        target = _trace(
            _op("proj", "LINEAR_MMQ", 6, flops=600_000_000_000), _op("norm", "rmsnorm", 6), _op("new", "norm", 1),
        )
        result = diff_ops_roofline(PROFILE, base, target)
        self.assertEqual(result["base_ms"], 18)
        self.assertEqual(result["target_ms"], 13)
        self.assertAlmostEqual(result["speedup"], 18 / 13)
        self.assertAlmostEqual(result["delta_pct"], -5 / 18 * 100)
        self.assertEqual([row["delta_ms"] for row in result["ops"]], [-9, 4, 1, -1])
        proj, norm, added, removed = result["ops"]
        self.assertEqual(proj["speedup"], 2.5)
        self.assertEqual(proj["bottleneck_shift"], "bandwidth → compute")
        self.assertIsNotNone(proj["base_ceiling_pct"])
        self.assertEqual(proj["target_ceiling_pct"], 50)
        self.assertEqual(norm["verdict"], "regression")
        self.assertEqual(added["base_ms"], 0)
        self.assertEqual(removed["target_ms"], 0)
        self.assertIsNone(added["speedup"])
        self.assertIsNone(removed["speedup"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile_path, base_path, target_path, out, md = [
                tmp_path / name for name in ("profile.json", "base.json", "target.json", "diff.json", "diff.md")
            ]
            for path, data in ((profile_path, PROFILE), (base_path, base), (target_path, target)):
                path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(main([
                "roofline-diff", "--profile", str(profile_path), "--base", str(base_path), "--target", str(target_path),
                "--out", str(out), "--md", str(md),
            ]), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), result)
            report = md.read_text(encoding="utf-8")
            self.assertIn("**improvement**", report)
            self.assertIn("**regression**", report)
            self.assertLess(report.index("| proj |"), report.index("| norm |"))

    def test_engine_diff_cli_passes_parity_flags_without_opening_windows(self):
        for kv_type, fa_args in [("q8_0", []), ("f16", ["--fa"])]:
            with self.subTest(kv_type=kv_type, fa_args=fa_args), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                fusionrt, llama, model, profile, out = [
                    tmp_path / name
                    for name in ("fusionrt.exe", "llama-completion.exe", "test.gguf", "GPU profile %1.json", "diff.json")
                ]
                fusionrt.touch(mode=0o755)
                llama.touch(mode=0o755)
                model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
                fusion_output = (
                    "prompt_toks=5 gen_toks=4 prefill_tok/s=800 decode_tok/s=220\n"
                    "output_ids: 1 2 3 4 5 6 7 8 9\noutput_text: passkey\n"
                )
                timings = "common_perf_print: eval time = 20.0 ms / 4 runs (5.00 ms per token, 200 tokens per second)\n"
                with patch("kernprobe.engine_audit.subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 0, fusion_output, ""),
                    subprocess.CompletedProcess([], 0, "passkey\n\n", timings),
                ]) as run:
                    self.assertEqual(main([
                        "engine-diff", "--fusionrt", str(fusionrt), "--llama", str(llama), "--model", str(model),
                        "--prompt", "find the key", "--kv-type", kv_type, "--max-seq", "32768", "--profile", str(profile),
                        "--spec-mtp", "--slots", "2", "--out", str(out), *fa_args,
                    ]), 0)
                fusion_call, llama_call = run.call_args_list
                for call in (fusion_call, llama_call):
                    self.assertEqual(call.kwargs["creationflags"], NO_WINDOW)
                fr_args, llama_args = fusion_call.args[0], llama_call.args[0]
                self.assertIn("--spec-mtp", fr_args)
                for args, expected in (
                    (fr_args, {"--kv-type": kv_type, "--max-seq": "32768", "--profile": str(profile), "--slots": "2"}),
                    (llama_args, {"-fa": "on", "-ctk": kv_type, "-ctv": kv_type, "-c": "32768"}),
                ):
                    for flag, value in expected.items():
                        self.assertEqual(args[args.index(flag) + 1], value)
                result = json.loads(out.read_text(encoding="utf-8"))
                self.assertTrue(result["exact_match"])
                self.assertAlmostEqual(result["speedup_factor"], 1.1)

    def test_fused_parity_indexes_generated_tokens_and_rejects_empty_generation(self):
        def output(ids):
            return subprocess.CompletedProcess([], 0, (
                f"prompt_toks=2 gen_toks={len(ids)} decode_tok/s=1\n"
                "output_ids: " + " ".join(map(str, [10, 11, *ids])) + "\noutput_text: \n"
            ), "")
        with tempfile.TemporaryDirectory() as tmp:
            engine, model = (Path(tmp) / name for name in ("fusionrt.exe", "test.gguf"))
            engine.touch(mode=0o755)
            model.touch()
            for a, b, index, error in [([20, 21], [20, 22], 1, None), ([], [], None, "zero_generated_tokens")]:
                with self.subTest(a=a, b=b), patch("kernprobe.engine_audit.subprocess.run", side_effect=[output(a), output(b)]):
                    result = run_engine_diff(mode="fused-vs-unfused", fusionrt=engine, model=model, prompt="test")
                    self.assertFalse(result["exact_match"])
                    self.assertTrue(result["prompt_ids_match"])
                    self.assertEqual(result["fused"]["generated_ids"], a)
                    self.assertEqual(result["first_diverging_token_idx"], index)
                    self.assertEqual(result["failure_reason"], error)
                    if index is not None:
                        first = result["first_token_divergence"]
                        self.assertEqual((first["index"], first["base_context"], first["target_context"]), (index, b, a))

    def test_layertrace_checks_unsampled_mean_and_max_abs(self):
        row = {"layer": 0, "op": "layer_out", "sample": [1.0] * 16, "norm_l2": 10.0, "mean": 0.1, "max_abs": 2.0}
        for field in ("mean", "max_abs"):
            with self.subTest(field=field):
                result = compare_layer_traces({"layers": [row]}, {"layers": [row | {field: row[field] + 0.1}]})
                self.assertFalse(result["matched"])
                self.assertEqual(result["first_diverging_layer"]["sample_max_abs"], 0)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            compare_layer_traces({"layers": []}, {"layers": []})
        unmeasured = {"layers": [{"layer": 0, "op": "layer_out"}]}
        self.assertFalse(compare_layer_traces(unmeasured, unmeasured)["matched"])

    def test_external_runner_suppresses_windows_console(self):
        with patch("kernprobe.runners.subprocess.run", return_value=subprocess.CompletedProcess(
            [], 0, "timestamp_period_ns=2.0\nvk_ticks=1500\nvk_ticks=2000\n", "",
        )) as run:
            self.assertEqual(ExternalCliRunner("probe.exe").run()["timing"]["median"], 3.5)
        self.assertEqual(run.call_args.kwargs["creationflags"], NO_WINDOW)

    def test_passkey_prompt_is_deterministic_and_contains_the_needle_at_midpoint(self):
        prompt, passkey = build_passkey_prompt(8192, seed=7, passkey="135790")
        self.assertEqual(build_passkey_prompt(8192, seed=7, passkey="135790"), (prompt, passkey))
        words = prompt.split()
        self.assertEqual(len(words), 8192)
        self.assertLessEqual(abs(words.index("135790.") - len(words) / 2), 16)
        self.assertEqual(prompt.count("135790"), 1)
        self.assertNotEqual(build_passkey_prompt(8192, seed=8, passkey=passkey)[0], prompt)
        self.assertEqual(build_passkey_prompt(8192, seed=7)[1], build_passkey_prompt(32768, seed=7)[1])

    def test_passkey_verdict_requires_exact_answer(self):
        for output, passed in [(" 042680\n", True), ("0426800", False), ("The key is 042680", False)]:
            with self.subTest(output=output):
                response = {"usage": {"prompt_tokens": 8192, "completion_tokens": 4}, "choices": [{"text": output}]}
                log = "prompt_tokens=8192 prefilled_tokens=8190 cached_tokens=2 prefill_ms=1000\r\n"
                result = _passkey_result(response, log, 1020, "042680")
                self.assertEqual(result["passed"], passed)
                self.assertEqual(result["prefill_tok/s"], 8190)
                self.assertEqual(result["decode_tok/s"], 200)

    def test_passkey_reads_legacy_and_extended_server_logs(self):
        response = {"usage": {"prompt_tokens": 1024, "completion_tokens": 4}, "choices": [{"text": "310982"}]}
        legacy = _passkey_result(response, "prompt_tokens=1024 prefill_ms=100\n", 120, "310982")
        self.assertEqual((legacy["prefill_scope"], legacy["prefilled_tokens"], legacy["decode_timing_source"]),
                         ("cold", 1024, "request_estimate"))
        line = ("prompt_tokens=1024 prefilled_tokens=512 cached_tokens=512 prefill_ms=100 "
                "decode_ms=10 decode_tok/s=123 spec_proposed=8 spec_accepted=3\r\n")
        result = _passkey_result(response, line, 600, "310982")
        self.assertEqual((result["decode_ms"], result["decode_tok/s"], result["spec_proposed"], result["spec_accepted"]),
                         (10, 123, 8, 3))
        self.assertEqual((result["prefill_scope"], result["prefilled_tokens"], result["cached_tokens"]),
                         ("prefix_reuse", 512, 512))
        with self.assertRaisesRegex(RuntimeError, "did not match"):
            _passkey_result(response, line.replace("prompt_tokens=1024", "prompt_tokens=1025"), 600, "310982")

    def test_longctx_cli_reports_each_length_and_kv_dtype_with_mocked_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fusionrt, model, profile, out, md = [
                tmp_path / name for name in ("fusionrt.exe", "test.gguf", "profile.json", "audit.json", "audit.md")
            ]
            fusionrt.touch(mode=0o755)
            model.touch()
            prompts = {}
            launches = []

            def request(_port, route, _timeout, payload=None):
                if route == "/health":
                    return {"status": "ok"}
                self.assertEqual(route, "/v1/completions")
                cmd, kwargs = launches[-1]
                kv_type = cmd[cmd.index("--kv-type") + 1]
                prompt = payload["prompt"]
                length = len(prompt.split())
                actual = length - 37
                if payload["max_tokens"] == 0:
                    return {"usage": {"prompt_tokens": actual}}
                depth = round(prompt.split().index("135790.") / length, 1)
                prompts[kv_type, actual, depth] = prompt
                failed = kv_type == "q8_0" and actual == 32768
                kwargs["stdout"].write(
                    f"prompt_tokens={actual} prefilled_tokens={actual} cached_tokens=0 prefill_ms=0.0001\r\n".encode()
                )
                return {"choices": [{"text": "135791" if failed else "135790"}],
                        "usage": {"prompt_tokens": actual, "completion_tokens": 4}}

            with (
                patch("kernprobe.engine_audit.subprocess.Popen") as popen,
                patch("kernprobe.engine_audit._request_fusionrt", side_effect=request),
            ):
                proc = popen.return_value
                proc.__enter__.return_value = proc
                proc.poll.return_value = None

                def launch(cmd, **kwargs):
                    launches.append((cmd, kwargs))
                    return proc

                popen.side_effect = launch
                self.assertEqual(main([
                    "longctx-audit", "--fusionrt", str(fusionrt), "--model", str(model), "--lengths", "8192,32768",
                    "--kv-types", "f16,q8_0", "--max-seq", "40000", "--profile", str(profile), "--seed", "7",
                    "--passkey", "135790", "--needle-depth", "0.2,0.8", "--spec-mtp", "--slots", "2",
                    "--out", str(out), "--md", str(md),
                ]), 1)
                self.assertEqual(proc.kill.call_count, 3)
            self.assertEqual(len(launches), 3)
            for (cmd, kwargs), (kv_type, capacity) in zip(launches, (("f16", "1"), ("f16", "40000"), ("q8_0", "40000"))):
                self.assertEqual(cmd[1], "serve")
                self.assertEqual(kwargs["creationflags"], NO_WINDOW)
                self.assertEqual(cmd[cmd.index("--max-seq") + 1], capacity)
                self.assertEqual(cmd[cmd.index("--profile") + 1], str(profile))
                self.assertEqual(cmd[cmd.index("--kv-type") + 1], kv_type)
                if capacity != "1":
                    self.assertIn("--spec-mtp", cmd)
                    self.assertEqual(cmd[cmd.index("--slots") + 1], "2")
            for length in (8192, 32768):
                for depth in (0.2, 0.8):
                    self.assertEqual(prompts["f16", length, depth], prompts["q8_0", length, depth])
                self.assertNotEqual(prompts["f16", length, 0.2], prompts["f16", length, 0.8])
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(result["passed"])
            self.assertEqual([(row["length"], row["needle_depth"], row["kv_type"], row["passed"]) for row in result["runs"]], [
                (length, depth, kv_type, length != 32768 or kv_type == "f16")
                for length in (8192, 32768) for depth in (0.2, 0.8) for kv_type in ("f16", "q8_0")
            ])
            for row in result["runs"]:
                self.assertEqual(row["target_tokens"] + 37, row["prompt_words"])
                self.assertEqual(row["actual_tokens"], row["target_tokens"])
                self.assertEqual(row["max_seq"], 40000)
            report = md.read_text(encoding="utf-8")
            self.assertIn("Prefill tok/s", report)
            self.assertIn("Decode timing", report)
            self.assertIn("PASS", report)
            self.assertIn("**FAIL**", report)

    def test_longctx_uses_engine_token_count_to_resize_or_fail_at_explicit_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fusionrt, model, out = [tmp_path / name for name in ("fusionrt.exe", "test.gguf", "audit.json")]
            fusionrt.touch(mode=0o755)
            model.touch()
            args = [
                "longctx-audit", "--fusionrt", str(fusionrt), "--model", str(model),
                "--lengths", "100", "--kv-types", "f16", "--steps", "16", "--passkey", "135790", "--out", str(out),
            ]

            for fixed, actual, expected_launches in [(None, 160, [1, 176]), (116, 160, [1]),
                                                     (170, 160, [1]), (None, 80, [1])]:
                with (
                    self.subTest(fixed=fixed, actual=actual),
                    patch("kernprobe.engine_audit.subprocess.Popen") as popen,
                    patch("kernprobe.engine_audit.http.client.HTTPConnection") as connection,
                ):
                    proc = popen.return_value
                    proc.__enter__.return_value = proc
                    proc.poll.return_value = None
                    launches = []

                    def launch(command, **kwargs):
                        capacity = int(command[command.index("--max-seq") + 1])
                        launches.append((capacity, kwargs["stdout"]))
                        return proc

                    def request(method, route, *request_args):
                        capacity, log = launches[-1]
                        status = 200
                        if route == "/health":
                            body = {"status": "ok", "max_seq": capacity}
                        elif actual >= capacity:
                            status = 400
                            body = {"error": {"message": f"Prompt ({actual} tokens) exceeds model context ({capacity})"}}
                        else:
                            log.write(b"prompt_tokens=160 prefilled_tokens=160 cached_tokens=0 prefill_ms=0.1\n")
                            body = {"usage": {"prompt_tokens": 160, "completion_tokens": 4},
                                    "choices": [{"text": "135790"}]}
                        response = connection.return_value.getresponse.return_value
                        response.status = status
                        response.read.return_value = json.dumps(body)

                    popen.side_effect = launch
                    connection.return_value.request.side_effect = request
                    expected_pass = fixed is None and actual >= 100
                    self.assertEqual(main(args if fixed is None else [*args, "--max-seq", str(fixed)]), int(not expected_pass))
                    self.assertEqual([capacity for capacity, _ in launches], expected_launches)
                    row = json.loads(out.read_text(encoding="utf-8"))["runs"][0]
                    self.assertEqual((row["target_tokens"], row["actual_tokens"]), (100, actual))
                    self.assertEqual(row["max_seq"], fixed if fixed is not None else actual + 16)
                    self.assertEqual(row["passed"], expected_pass)
                    if actual < 100:
                        self.assertIn("fell short of tier", row["error"])


if __name__ == "__main__":
    unittest.main()
