"""Ecosystem integration tests: cross-report compare, MCP round-trip, and sibling project report validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernprobe.compare import compare_reports, format_compare_markdown, mann_whitney_u
from kernprobe.schema import utc_now_iso, validate_report


def _make_sample_report(entries: list[dict]) -> dict:
    return {
        "schema_version": "bench_report.v1",
        "generated_at": utc_now_iso(),
        "tool": {"name": "kernprobe", "version": "0.2.0"},
        "hardware": {
            "host": {"os": "Windows 11", "arch": "AMD64"},
            "devices": [{
                "index": 0, "name": "Test GPU", "backend": "cuda",
                "device_uuid": "00000000-0000-4000-8000-000000000001",
            }],
        },
        "methodology": {
            "l2_flush": {"enabled": True, "buffer_bytes": 75497472, "device_l2_bytes": 37748736},
            "interleaved_ab": {"enabled": True, "pattern": "ABBA"},
            "timer_backend": "cuda_event",
        },
        "benchmarks": [{"shape": [8, 8], "dtype": "fp16"} | entry for entry in entries],
    }


def _find_sibling_bin(env_var: str, sibling_rel: str) -> Path | None:
    override = os.environ.get(env_var)
    if override:
        p = Path(override)
        return p if p.exists() else None
    repo_root = Path(__file__).resolve().parent.parent
    cand = repo_root.parent / sibling_rel
    return cand if cand.exists() else None


class TestEcosystemIntegration(unittest.TestCase):
    def test_mann_whitney_and_compare_cli_md_and_json(self) -> None:
        mw = mann_whitney_u([100.0, 102.0, 99.0, 101.0, 98.0], [50.0, 51.0, 49.0, 52.0, 48.0])
        self.assertLess(mw["p_value"], 0.02)
        self.assertEqual(mw["u_stat"], 0.0)

        base = _make_sample_report(
            [
                {
                    "id": "gemm_fp16",
                    "suite": "llm_matrix",
                    "name": "gemm_fp16",
                    "backend": "cuda",
                    "timing": {
                        "unit": "ms",
                        "samples_count": 20,
                        "median": 1.0,
                        "iqr": 0.05,
                        "p95": 1.08,
                        "bootstrap_ci": {"level": 0.95, "low": 0.97, "high": 1.03, "resamples": 1000},
                        "clock_temp_samples": [],
                    },
                    "status": "pass",
                },
                {
                    "id": "gdn_step",
                    "suite": "fused_vs_unfused",
                    "name": "gdn_step",
                    "backend": "cuda",
                    "timing": {
                        "unit": "us",
                        "samples_count": 20,
                        "median": 40.0,
                        "iqr": 2.0,
                        "p95": 43.0,
                        "bootstrap_ci": {"level": 0.95, "low": 39.0, "high": 41.0, "resamples": 1000},
                        "clock_temp_samples": [],
                    },
                    "status": "pass",
                },
            ]
        )
        target = _make_sample_report(
            [
                {
                    "id": "gemm_fp16",
                    "suite": "llm_matrix",
                    "name": "gemm_fp16",
                    "backend": "cuda",
                    "timing": {
                        "unit": "us",
                        "samples_count": 20,
                        "median": 500.0,  # 0.5 ms -> 2x faster than 1.0 ms!
                        "iqr": 20.0,
                        "p95": 530.0,
                        "bootstrap_ci": {"level": 0.95, "low": 490.0, "high": 510.0, "resamples": 1000},
                        "clock_temp_samples": [],
                    },
                    "status": "pass",
                },
                {
                    "id": "gdn_step",
                    "suite": "fused_vs_unfused",
                    "name": "gdn_step",
                    "backend": "cuda",
                    "timing": {
                        "unit": "us",
                        "samples_count": 20,
                        "median": 60.0,  # 50% slower -> regression!
                        "iqr": 2.5,
                        "p95": 65.0,
                        "bootstrap_ci": {"level": 0.95, "low": 58.5, "high": 61.5, "resamples": 1000},
                        "clock_temp_samples": [],
                    },
                    "status": "pass",
                },
            ]
        )

        self.assertEqual(validate_report(base), [])
        self.assertEqual(validate_report(target), [])

        cmp_res = compare_reports(base, target)
        self.assertEqual(cmp_res["summary"]["improvements"], 1)
        self.assertEqual(cmp_res["summary"]["regressions"], 1)
        self.assertTrue(cmp_res["summary"]["has_regression"])
        by_id = {c["id"]: c for c in cmp_res["comparisons"]}
        self.assertEqual(by_id["gemm_fp16"]["verdict"], "improvement")
        self.assertAlmostEqual(by_id["gemm_fp16"]["speedup"], 2.0, places=3)
        self.assertEqual(by_id["gdn_step"]["verdict"], "regression")

        md = format_compare_markdown(cmp_res)
        self.assertIn("| `gemm_fp16` |", md)
        self.assertIn("**regression**", md)

        # Verify CLI `kernprobe compare` end-to-end
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            b_path = tmp / "base.json"
            t_path = tmp / "target.json"
            out_md = tmp / "diff.md"
            out_json = tmp / "diff.json"
            b_path.write_text(json.dumps(base), encoding="utf-8")
            t_path.write_text(json.dumps(target), encoding="utf-8")

            p1 = subprocess.run(
                [sys.executable, "-m", "kernprobe", "compare", str(b_path), str(t_path), "--out", str(out_md)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertIn("gemm_fp16", out_md.read_text(encoding="utf-8"))

            p2 = subprocess.run(
                [
                    sys.executable, "-m", "kernprobe", "compare",
                    str(b_path), str(t_path), "--fail-on-regression", "--out", str(out_json),
                ],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self.assertEqual(p2.returncode, 1)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(parsed["summary"]["has_regression"])

    def test_mcp_compare_reports_stdio_roundtrip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)

        base = _make_sample_report([
            {
                "id": "k1",
                "suite": "s",
                "name": "k1",
                "backend": "cuda",
                "timing": {
                    "unit": "us",
                    "samples_count": 10,
                    "median": 100.0,
                    "iqr": 2.0,
                    "p95": 104.0,
                    "bootstrap_ci": {"level": 0.95, "low": 98.0, "high": 102.0},
                    "clock_temp_samples": [],
                },
                "status": "pass",
            }
        ])
        target = _make_sample_report([
            {
                "id": "k1",
                "suite": "s",
                "name": "k1",
                "backend": "cuda",
                "timing": {
                    "unit": "us",
                    "samples_count": 10,
                    "median": 50.0,
                    "iqr": 1.0,
                    "p95": 52.0,
                    "bootstrap_ci": {"level": 0.95, "low": 49.0, "high": 51.0},
                    "clock_temp_samples": [],
                },
                "status": "pass",
            }
        ])

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "compare_reports",
                    "arguments": {"base_report": base, "target_report": target},
                },
            },
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "kernprobe", "mcp"],
            input=stdin_payload,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        resps = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in resps], [1, 2, 3])
        tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
        self.assertIn("compare_reports", tool_names)
        cmp_payload = json.loads(resps[2]["result"]["content"][1]["text"])
        self.assertEqual(cmp_payload["summary"]["improvements"], 1)
        self.assertEqual(cmp_payload["comparisons"][0]["verdict"], "improvement")

    def test_validate_inferpeak_report_if_present(self) -> None:
        exe = _find_sibling_bin("INFERPEAK_BIN", "inferpeak/build/inferpeak.exe")
        if exe is None:
            self.skipTest("inferpeak binary not present in sibling workspace")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "inferpeak_cpu.json"
            proc = subprocess.run(
                [str(exe), "--backend", "cpu", "--suite", "gemm", "--quick", "--iters", "3", "--warmup", "0",
                 "--json", str(out_json)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(validate_report(report), [])
            self.assertEqual(report["methodology"]["interleaved_ab"]["warmup_iters"], 0)
            self.assertTrue(report["benchmarks"])
            for entry in report["benchmarks"]:
                self.assertEqual(entry["timing"]["samples_count"], 3)

    def test_validate_fusionrt_report_if_present(self) -> None:
        exe = _find_sibling_bin("FUSIONRT_BIN", "fusionrt/build/fusionrt.exe")
        if exe is None:
            self.skipTest("fusionrt binary not present in sibling workspace")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "fusionrt_bench.json"
            proc = subprocess.run(
                [str(exe), "bench", "--suite", "kernels", "--iters", "3", "--output", str(out_json)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            if proc.returncode != 0:
                # Fallback to default `bench --output` if suite flag varies across versions
                proc = subprocess.run(
                    [str(exe), "bench", "--output", str(out_json)],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90,
                )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(validate_report(report), [])

    def test_cli_suite_invocation(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        ip_exe = _find_sibling_bin("INFERPEAK_BIN", "inferpeak/build/inferpeak.exe")
        fr_exe = _find_sibling_bin("FUSIONRT_BIN", "fusionrt/build/fusionrt.exe")
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable, "-m", "kernprobe", "suite",
                "--out-dir", tmpdir, "--skip-selftest", "--quick",
            ]
            if ip_exe:
                cmd.extend(["--inferpeak", str(ip_exe)])
            if fr_exe:
                cmd.extend(["--fusionrt", str(fr_exe)])
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=180,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.assertEqual(proc.returncode, int(not (ip_exe or fr_exe)), proc.stderr + proc.stdout)
            summary = Path(tmpdir) / "suite_summary.md"
            self.assertTrue(summary.exists())
            self.assertIn("GPU Toolchain Suite Summary", summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
