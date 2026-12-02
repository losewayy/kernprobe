"""Regression checks for CLI benchmark gates and device selection."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kernprobe.cli import main
from kernprobe.mcp import handle_jsonrpc_message
from kernprobe.schema import utc_now_iso
from kernprobe.timing import BenchConfig, benchmark_interleaved_ab, benchmark_single, compute_timing_stats
from kernprobe.webui import UiConfig, UiState


TARGET = "kernprobe.selftest.torch_faults:torch_clean_identity"


def _case(case_id, status="pass", **extra):
    entry = {
        "id": case_id, "name": case_id, "suite": "test", "backend": "cpu", "status": status,
        "shape": [8], "dtype": "fp32", "device_index": 0,
    }
    if status == "pass":
        entry["timing"] = compute_timing_stats([1.0, 1.1, 1.2])
    return entry | extra


def _report(cases):
    return {
        "schema_version": "bench_report.v1",
        "generated_at": utc_now_iso(),
        "tool": {"name": "test", "version": "1"},
        "hardware": {
            "host": {"os": "test", "arch": "x64"},
            "devices": [{"index": 0, "name": "CPU", "backend": "cpu"}],
            "nvml_telemetry": {"available": False},
        },
        "methodology": {
            "l2_flush": {"enabled": False, "buffer_bytes": 0},
            "interleaved_ab": {"enabled": False, "warmup_iters": 0},
            "timer_backend": "cpu_chrono",
        },
        "benchmarks": cases,
    }


class TestBenchmarkContracts(unittest.TestCase):
    def test_compare_gate_requires_baseline_coverage_and_a_real_match(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            base, target, out = (Path(tmp) / name for name in ("base.json", "target.json", "diff.json"))
            base.write_text(json.dumps(_report([_case("a"), _case("b")])), encoding="utf-8")
            args = ["compare", str(base), str(target), "--out", str(out), "--fail-on-regression"]
            for cases, strict, partial in [
                ([_case("a")], 1, 0),
                ([_case("other")], 1, 1),
                ([], 1, 1),
                ([_case("a"), _case("b", "skip")], 1, 1),
                ([_case("a", timing=None), _case("b", timing=None)], 1, 1),
                ([_case("a"), _case("b")], 0, 0),
            ]:
                with self.subTest(cases=[case["id"] for case in cases], strict=strict, partial=partial):
                    target.write_text(json.dumps(_report(cases)), encoding="utf-8")
                    self.assertEqual(main(args), strict)
                    self.assertEqual(main([*args, "--allow-partial"]), partial)

    def test_suite_rejects_empty_failed_and_unexpectedly_skipped_companion_cases(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            exe = out / "inferpeak.exe"
            exe.touch()
            args = ["suite", "--out-dir", tmp, "--skip-selftest", "--inferpeak", str(exe)]

            def run(command, **kwargs):
                (out / "device_profile.json").write_text('{"schema_version":"device_profile.v1"}', encoding="utf-8")
                (out / "inferpeak.json").write_text(json.dumps(_report(cases)), encoding="utf-8")
                return subprocess.CompletedProcess(command, 0)

            for cases, expected, note in [
                ([], 1, "No valid benchmark cases ran"),
                ([_case("a", timing=compute_timing_stats([0.0]))], 1, "invalid timing"),
                ([_case("a"), _case("b", "fail", notes="kernel failed")], 1, "kernel failed"),
                ([_case("a"), _case("b", "skip", notes="buffer unavailable")], 1, "buffer unavailable"),
                ([_case("a"), _case("b", "skip", notes="unsupported", expected_skip=True)], 0, "**PASS**"),
                ([_case("a"), _case("b", "skip", notes="memory", expected_skip=True, skip_reason="memory_budget")],
                 0, "**PASS**"),
                ([_case("a"), _case("b", "skip", suite="transfer", notes="memory",
                                    expected_skip=True, skip_reason="memory_budget")],
                 1, "no measurements for the memory-capped probe group"),
            ]:
                with (
                    self.subTest(note=note),
                    patch("kernprobe.cli._resolve_companion_exe", side_effect=[exe, None]),
                    patch("kernprobe.suite.subprocess.run", side_effect=run),
                    patch("kernprobe.cli.collect_hardware_info", return_value={}),
                ):
                    self.assertEqual(main(args), expected)
                    self.assertIn(note, (out / "suite_summary.md").read_text(encoding="utf-8"))
                    self.assertEqual((out / "device_profile.json").exists(), expected == 0)

    def test_strict_compare_rejects_each_workload_mismatch_even_with_another_match(self):
        gpu = "00000000-0000-4000-8000-000000000001"

        def report(entry, backend="cuda", uuid=gpu, index=0):
            gpu_entry = entry | {"backend": "pytorch" if backend == "cuda" else "cpu", "device_index": index}
            result = _report([_case("shared"), gpu_entry])
            # This fixture is a mixed report, with per-entry device identity.
            result["hardware"]["devices"].append(
                {"index": index, "backend": "cuda", "name": "Test GPU", "device_uuid": uuid},
            )
            return result

        reference = _case("target", name=TARGET)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            base, target, out = (Path(tmp) / name for name in ("base.json", "target.json", "diff.json"))
            base.write_text(json.dumps(report(reference)), encoding="utf-8")
            args = ["compare", str(base), str(target), "--out", str(out), "--fail-on-regression", "--allow-partial"]
            for field, changed in [
                ("name", report(reference | {"name": "other:callable"})),
                ("shape", report(reference | {"shape": [16]})),
                ("dtype", report(reference | {"dtype": "fp16"})),
                ("resolved_backend", report(reference, backend="cpu")),
                ("device_identity", report(reference, uuid="00000000-0000-4000-8000-000000000002")),
                ("device_identity", report(reference, uuid=None)),
            ]:
                with self.subTest(field=field):
                    target.write_text(json.dumps(changed), encoding="utf-8")
                    self.assertEqual(main(args), 1)
                    details = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(details["summary"]["comparable_count"], 1)
                    row = next(row for row in details["comparisons"] if row["id"] == "target")
                    self.assertEqual(row["verdict"], "incomparable")
                    self.assertIn(field, row["contract_mismatches"])
                    self.assertNotIn("speedup", row)
            target.write_text(json.dumps(report(reference, index=1)), encoding="utf-8")
            self.assertEqual(main(args), 0)

    def test_suite_pins_fusionrt_and_rejects_conflicting_profile_or_trace_identity(self):
        selected = "00000000-0000-4000-8000-000000000001"
        wrong = "00000000-0000-4000-8000-000000000002"
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            ip, fr = out / "inferpeak.exe", out / "fusionrt.exe"
            (out / "test.gguf").touch()
            trace = out / "fusionrt_ops_trace.json"
            for profile_uuid, trace_uuid, applied_hbm, expected in [
                (selected, selected, 548.956737, 0),
                (wrong, None, None, 1),
                (selected, wrong, 548.956737, 1),
                (selected, None, 548.956737, 1),
                (selected, selected, None, 1),
                (selected, selected, 530.0, 1),
            ]:
                with self.subTest(profile_uuid=profile_uuid, trace_uuid=trace_uuid, applied_hbm=applied_hbm):
                    calls = []

                    def run(command, **kwargs):
                        calls.append(command[1])
                        self.assertEqual(kwargs["creationflags"], subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                        if command[0] == str(ip):
                            self.assertEqual(command[command.index("--device") + 1], "1")
                            (out / "device_profile.json").write_text(json.dumps({
                                "schema_version": "device_profile.v1", "backend": "cuda",
                                "device_index": 4, "device_name": "Previous CUDA enumeration", "device_uuid": profile_uuid,
                                "generated_at": "2026-01-01T00:00:00Z",
                                "measured_hbm_bw_gbps": 548.9567373969003,
                                "pcie_h2d_gbps": 14.23573873011667,
                            }), encoding="utf-8")
                            (out / "inferpeak.json").write_text(json.dumps(_report([_case("a")])), encoding="utf-8")
                        elif command[1] == "bench":
                            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], f"GPU-{selected}")
                            (out / "fusionrt_bench.json").write_text(json.dumps(_report([_case("a")])), encoding="utf-8")
                        else:
                            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], f"GPU-{selected}")
                            self.assertEqual(command[command.index("--backend") + 1], "cuda")
                            content = {"backend": "cuda", "device_index": 0,
                                       "ops": [{"name": "op", "total_ms": 1.0}]}
                            if trace_uuid:
                                content["device_uuid"] = trace_uuid
                            if applied_hbm is not None:
                                content["applied_device_profile"] = {
                                    "backend": "cuda", "device_index": 4, "device_uuid": selected,
                                    "loaded_from_file": True, "measured_hbm_bw_gbps": applied_hbm,
                                    "generated_at": "2026-01-01T00:00:00Z", "pcie_h2d_gbps": 14.2357387,
                                }
                            trace.write_text(json.dumps(content), encoding="utf-8")
                        return subprocess.CompletedProcess(command, 0)

                    with (
                        patch("kernprobe.cli._resolve_companion_exe", side_effect=[ip, fr]),
                        patch("kernprobe.cli.collect_hardware_info", return_value={}),
                        patch("kernprobe.suite.subprocess.run", side_effect=run),
                        patch("torch.cuda.is_available", return_value=True),
                        patch("torch.cuda.device_count", return_value=2),
                        patch("torch.cuda.get_device_properties",
                              return_value=SimpleNamespace(name="Second GPU", uuid=selected)) as props,
                    ):
                        self.assertEqual(main(["suite", "--out-dir", tmp, "--device", "1", "--skip-selftest"]), expected)
                        self.assertTrue(all(call.args == (1,) for call in props.call_args_list))
                    self.assertEqual("run" in calls, profile_uuid == selected)
                    self.assertEqual(trace.exists(), expected == 0)
                    if expected == 0:
                        result = json.loads(trace.read_text(encoding="utf-8"))
                        self.assertEqual((result["device_index"], result["device_uuid"]), (1, selected))
                        self.assertTrue(result["applied_device_profile_verified"])

    def test_webui_suite_job_uses_cli_gates_for_selftest_and_timing(self):
        for broken in ("selftest", "timing"):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                ip = out / "inferpeak.exe"
                state = UiState(UiConfig(data_dir=out, inferpeak_exe=ip))
                st = {"passed": 1, "total": 1, "all_passed": broken != "selftest",
                      "results": [{"id": "one", "passed": True}]}

                def run(command, **kwargs):
                    (out / "device_profile.json").write_text('{"schema_version":"device_profile.v1"}', encoding="utf-8")
                    cases = [_case("a")] if broken != "timing" else []
                    (out / "inferpeak.json").write_text(json.dumps(_report(cases)), encoding="utf-8")
                    return subprocess.CompletedProcess(command, 0)

                with (
                    patch("kernprobe.suite.run_fault_injection_suite", return_value=st),
                    patch("kernprobe.suite.subprocess.run", side_effect=run),
                ):
                    job_id = state.start_job("suite", state.run_suite_sync)
                    deadline = time.monotonic() + 5
                    while state.get_job(job_id)["status"] == "running" and time.monotonic() < deadline:
                        time.sleep(0.01)
                    job = state.get_job(job_id)
                    self.assertEqual(job["status"], "error")
                    self.assertIn("selftest had failed" if broken == "selftest" else "No valid benchmark cases ran",
                                  job["error"])

    def test_nonpositive_iterations_stop_before_device_resolution_or_warmup(self):
        for count in (0, -2):
            with self.subTest(count=count), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with patch("kernprobe.cli.resolve_device", side_effect=AssertionError("device was resolved")):
                    with self.assertRaises(SystemExit) as exc:
                        main(["bench", "--target", TARGET, "--iters", str(count)])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("--iters must be at least 1", stderr.getvalue())
                config = BenchConfig(warmup_iters=2, measured_iters=count)
                def warmup():
                    self.fail("warmup ran with invalid measured iterations")
                with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA was queried")):
                    with self.assertRaisesRegex(ValueError, "measured_iters"):
                        benchmark_single(warmup, config)
                    with self.assertRaisesRegex(ValueError, "measured_iters"):
                        benchmark_interleaved_ab(warmup, warmup, config)

    def test_suite_cannot_pass_when_all_stages_are_skipped(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kernprobe.cli._resolve_companion_exe", return_value=None),
            patch("kernprobe.cli.collect_hardware_info", return_value={}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["suite", "--out-dir", tmp, "--skip-selftest"]), 1)
            report = (Path(tmp) / "suite_summary.md").read_text(encoding="utf-8")
            self.assertIn("No valid cases ran in the suite", report)

    def test_requested_cuda_returns_a_structured_error_before_loading_the_callable(self):
        with patch("torch.cuda.is_available", return_value=False):
            for command, extra in [("bench", []), ("audit", ["--reference", "missing:ref"])]:
                with self.subTest(command=command), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(main([command, "--target", "missing:fn", "--device", "cuda:1", *extra]), 2)
                    self.assertEqual(json.loads(stderr.getvalue())["error"]["code"], "cuda_unavailable")

            for tool in ("bench_kernel", "audit_kernel"):
                with self.subTest(tool=tool):
                    response = self._call_tool(tool, device="cuda", target="missing:fn", reference="missing:ref")
                    self.assertEqual(response["error"]["data"]["code"], "cuda_unavailable")

    def test_auto_reports_cpu_timing_and_skipped_cuda_checks(self):
        with patch("torch.cuda.is_available", return_value=False):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["bench", "--target", TARGET, "--device", "auto", "--iters", "2"]), 0)
            bench = json.loads(output.getvalue())["methodology"]
            self.assertEqual(bench["resolved_backend"], "cpu")
            self.assertEqual(bench["timer_backend"], "cpu_chrono")
            self.assertEqual(
                {row["check"] for row in bench["skipped_gpu_checks"]},
                {"cuda_graph_split", "l2_flush", "nvml_telemetry"},
            )
            response = self._call_tool("audit_kernel", device="auto", target=TARGET, reference=TARGET)
            audit = json.loads(response["result"]["content"][1]["text"])["methodology"]
            self.assertEqual(audit["resolved_device"], "cpu")
            self.assertIn("cuda_graph_safety", {row["check"] for row in audit["skipped_gpu_checks"]})

    def test_requested_cuda_ordinal_must_exist(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertEqual(main(["bench", "--target", "missing:fn", "--device", "cuda:1"]), 2)
            self.assertEqual(json.loads(stderr.getvalue())["error"]["code"], "cuda_device_unavailable")

    @staticmethod
    def _call_tool(name, **arguments):
        return handle_jsonrpc_message(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments},
        }))
