"""Tests for bench_report.v1.json schema validation."""

import unittest

from kernprobe.schema import load_schema, utc_now_iso, validate_report


class TestSchema(unittest.TestCase):
    def test_schema_loads_cleanly(self) -> None:
        schema = load_schema()
        self.assertEqual(schema["properties"]["schema_version"]["const"], "bench_report.v1")

    def test_valid_report_passes(self) -> None:
        report = {
            "schema_version": "bench_report.v1",
            "generated_at": utc_now_iso(),
            "tool": {"name": "kernprobe", "version": "0.1.0"},
            "hardware": {
                "host": {"os": "Windows 11", "arch": "AMD64"},
                "devices": [{"index": 0, "name": "Test GPU", "backend": "cuda"}],
            },
            "methodology": {
                "l2_flush": {"enabled": True, "buffer_bytes": 75497472, "device_l2_bytes": 37748736},
                "interleaved_ab": {"enabled": True, "pattern": "ABBA"},
                "timer_backend": "cuda_graph_split",
            },
            "benchmarks": [
                {
                    "id": "case_1",
                    "suite": "microbenchmark",
                    "name": "scale_f16",
                    "backend": "cuda",
                    "dtype": "fp16",
                    "shape": [129, 71],
                    "timing": {
                        "unit": "us",
                        "samples_count": 20,
                        "median": 12.5,
                        "iqr": 0.8,
                        "p95": 14.1,
                        "bootstrap_ci": {"level": 0.95, "low": 12.1, "high": 12.9, "resamples": 1000},
                        "clock_temp_samples": [{"timestamp_ms": 0.0, "sm_clock_mhz": 2100.0, "temp_c": 55.0}],
                    },
                    "numerical_audit": {
                        "reference_dtype": "fp64",
                        "target_dtype": "fp16",
                        "num_elements": 9159,
                        "passed": True,
                        "max_abs": 0.001,
                        "rel_l2": 0.0002,
                        "cosine_similarity": 0.99999,
                        "sqnr_db": 74.0,
                        "ulp": {"p50": 0.0, "p99": 1.0, "max": 2.0},
                        "max_error_coords": [12, 70],
                    },
                    "status": "pass",
                }
            ],
        }
        self.assertEqual(validate_report(report), [])

    def test_invalid_report_is_rejected(self) -> None:
        bad = {"schema_version": "wrong", "tool": {"name": "x"}}
        errs = validate_report(bad)
        self.assertGreater(len(errs), 0)


if __name__ == "__main__":
    unittest.main()
