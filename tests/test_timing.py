"""Tests for anti-noise timing engine: L2 flush, A-B-A-B, Graph split, NVML, Vulkan parser."""

import json
import unittest

import torch

from kernprobe.compare import compare_reports
from kernprobe.schema import utc_now_iso, validate_report
from kernprobe.telemetry import collect_hardware_info, get_device_l2_bytes
from kernprobe.timing import (
    BenchConfig,
    L2CacheFlusher,
    benchmark_interleaved_ab,
    benchmark_single,
    compute_timing_stats,
    parse_vulkan_timestamp_output,
)


class TestTiming(unittest.TestCase):
    def test_strict_compare_binds_primary_timer_cache_and_warmup_protocol(self) -> None:
        def report(timer, enabled, size, *, ab=True, pattern="ABBA", warmup=10):
            return {
                "tool": {"name": "kernprobe"},
                "methodology": {"timer_backend": timer, "l2_flush": {"enabled": enabled, "buffer_bytes": size},
                                "interleaved_ab": {"enabled": ab, "pattern": pattern, "warmup_iters": warmup}},
                "hardware": {"devices": [
                    {"backend": "cuda", "index": 0, "device_uuid": "00000000-0000-4000-8000-000000000001"},
                ]},
                "benchmarks": [{
                    "id": "linear", "name": "linear", "backend": "pytorch", "device_index": 0,
                    "shape": [32, 64], "dtype": "fp16", "status": "pass",
                    "timing": compute_timing_stats([1.0, 1.1, 1.2]),
                }],
            }

        base = report("cuda_event", True, 64 * 1024**2)
        for target, fields in (
            (report("cpu_chrono", True, 64 * 1024**2), {"timer_backend"}),
            (report("cuda_event", False, 0), {"l2_flush_enabled", "l2_flush_buffer_bytes"}),
            (report("cuda_event", True, 32 * 1024**2), {"l2_flush_buffer_bytes"}),
            (report("cuda_event", True, 64 * 1024**2, ab=False), {"interleaved_ab", "interleaved_pattern"}),
            (report("cuda_event", True, 64 * 1024**2, pattern="ABAB"), {"interleaved_pattern"}),
            (report("cuda_event", True, 64 * 1024**2, warmup=0), {"warmup_iters"}),
            (report("cuda_event", True, 64 * 1024**2, warmup=None), {"warmup_iters"}),
        ):
            result = compare_reports(base, target, strict_contract=True)
            self.assertEqual(result["summary"]["comparable_count"], 0)
            self.assertEqual(set(result["comparisons"][0]["contract_mismatches"]), fields)

        old = report("cuda_graph_split", True, 64 * 1024**2)
        self.assertEqual(compare_reports(base, old, strict_contract=True)["summary"]["comparable_count"], 1)
        for value in (float("nan"), float("inf"), -1.0):
            with self.assertRaisesRegex(ValueError, "Regression threshold"):
                compare_reports(base, old, regression_threshold_pct=value, strict_contract=True)
        for value in (float("nan"), 0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "Significance alpha"):
                compare_reports(base, old, alpha=value, strict_contract=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_l2_flusher_exceeds_device_l2(self) -> None:
        l2 = get_device_l2_bytes(0)
        flusher = L2CacheFlusher(0)
        self.assertGreater(flusher.buffer_bytes, l2)
        flusher.flush()
        torch.cuda.synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_single_and_interleaved_ab_cuda_timing(self) -> None:
        x = torch.randn((512, 512), dtype=torch.float16, device="cuda")
        cfg = BenchConfig(warmup_iters=3, measured_iters=15, l2_flush=True, measure_graph_split=True, nvml_sample_every=5)

        stats, meth = benchmark_single(lambda: x * 2.0, config=cfg)
        self.assertTrue(meth["l2_flush"]["enabled"])
        self.assertGreater(meth["l2_flush"]["buffer_bytes"], meth["l2_flush"]["device_l2_bytes"])
        self.assertIn("graph_split", stats)
        self.assertGreater(stats["median"], 0.0)
        self.assertGreaterEqual(stats["iqr"], 0.0)
        self.assertGreaterEqual(len(stats["clock_temp_samples"]), 2)

        ab = benchmark_interleaved_ab(lambda: x * 2.0, lambda: (x * 2.0) + 1.0, config=cfg)
        self.assertTrue(ab["methodology"]["interleaved_ab"]["enabled"])
        self.assertEqual(ab["methodology"]["interleaved_ab"]["pattern"], "ABBA")

        report = {
            "schema_version": "bench_report.v1",
            "generated_at": utc_now_iso(),
            "tool": {"name": "kernprobe", "version": "0.1.0"},
            "hardware": collect_hardware_info(0),
            "methodology": ab["methodology"],
            "benchmarks": [
                {
                    "id": "a",
                    "suite": "test",
                    "name": "mul",
                    "backend": "pytorch",
                    "timing": ab["timing_a"],
                    "status": "pass",
                }
            ],
        }
        self.assertEqual(validate_report(report), [])

    def test_vulkan_timestamp_parser(self) -> None:
        payload = json.dumps({
            "timestamp_period_ns": 1.0,
            "timestamps_ticks": [[1000, 3500], [4000, 6200], [7000, 9600]],
        })
        stats = parse_vulkan_timestamp_output(payload)
        self.assertEqual(stats["unit"], "us")
        self.assertEqual(stats["samples_count"], 3)
        self.assertAlmostEqual(stats["median"], 2.5, places=4)

        txt_stats = parse_vulkan_timestamp_output("timestamp_period_ns=2.0\nvk_ticks=1500\nvk_ticks=2000\n")
        self.assertEqual(txt_stats["samples_count"], 2)
        self.assertAlmostEqual(txt_stats["median"], 3.5, places=4)


if __name__ == "__main__":
    unittest.main()
