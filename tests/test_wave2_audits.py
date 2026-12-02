import html
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernprobe.cli import main
from kernprobe.engine_audit import (
    _passkey_result, build_passkey_prompt, compare_layer_traces, format_engine_diff_markdown, run_engine_diff,
)
from kernprobe.roofline import (
    attribute_ops_roofline, diff_ops_roofline, extract_hardware_ceilings, format_roofline_diff_markdown,
    format_roofline_markdown,
)
from kernprobe.runners import ExternalCliRunner
from kernprobe.schema import read_json_object


PROFILE = {
    "backend": "cuda", "device_index": 0,
    "measured_hbm_bw_gbps": 1000, "measured_fp16_tc_tflops": 100, "measured_int8_tc_tflops": 200,
    "empirical_l2_bytes": 32 * 1024**2, "l2_read_gbps": 4000,
}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _op(name, kind, ms, *, calls=1, byte_count=4 * 1024**2, flops=0, **extra):
    return {"name": name, "kind": kind, "total_ms": ms, "calls": calls, "bytes": byte_count, "flops": flops, **extra}


def _trace(*ops):
    return {
        "model": "tiny.gguf", "mode": "prefill", "backend": "cuda",
        "total_ms": sum(op["total_ms"] for op in ops), "ops": list(ops),
    }


class TestWave2Audits(unittest.TestCase):
    def test_canonical_roofline_supplies_fp8_fp4_without_filling_missing_ceilings_from_rows(self):
        identity = {"backend": "cuda", "device_index": 0, "device_name": "GPU", "uuid": None}
        report = {
            "schema_version": "bench_report.v1", "roofline_summary_version": 1,
            "roofline": identity | {"hbm_bw_gbs": 999, "fp32_tflops": 50, "l2_size_source": "unavailable"},
            "hardware": {"devices": [{"backend": "cuda", "index": 0, "l2_cache_bytes": 32 * 1024**2}]},
            "roofline_by_device": [identity | {
                "hbm_bw_gbs": 500, "l2_size_source": "unavailable", "fp8_tflops": 200, "fp4_tflops": 400,
            }],
            "benchmarks": [{
                "id": "cuda0.gemm.fp32.4096", "suite": "gemm", "dtype": "fp32", "backend": "cuda",
                "device_index": 0, "status": "pass", "metrics": {"achieved_tflops": 50},
                "timing": {"unit": "us", "samples_count": 3, "median": 1.1, "iqr": 0.2, "p95": 1.2,
                           "bootstrap_ci": {"low": 1.0, "high": 1.2}},
            }],
        }
        trace = _trace(
            _op("linear_fp8", "gemm", 1, flops=20e9, compute_class="fp8_tensor_core"),
            _op("linear_fp4", "gemm", 1, flops=40e9, compute_class="nvfp4"),
        )
        result = attribute_ops_roofline(report, trace)
        self.assertEqual(result["hardware"]["measured_hbm_bw_gbps"], 500)
        self.assertEqual(result["hardware"]["measured_fp8_tc_tflops"], 200)
        self.assertEqual(result["hardware"]["measured_fp4_tc_tflops"], 400)
        self.assertIsNone(result["hardware"]["measured_fp32_tflops"])
        self.assertIsNone(result["hardware"]["l2_size_bytes"])
        self.assertEqual(result["hardware"]["l2_size_source"], "unavailable")
        self.assertEqual({op["compute_dtype"]: op["ceiling_pct"] for op in result["ops"]}, {"fp8": 10, "fp4": 10})
        with self.assertRaisesRegex(ValueError, "No canonical inferpeak Roofline summary"):
            attribute_ops_roofline(report | {"roofline_by_device": []}, trace)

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
        self.assertEqual(result["hardware"]["l2_size_source"], "empirical")
        self.assertIn("| Bytes/call |", format_roofline_markdown(result))
        with self.assertRaisesRegex(ValueError, "Invalid calls"):
            attribute_ops_roofline(PROFILE, _trace({**repeated, "calls": 0}))

    def test_roofline_compute_ceiling_for_modern_op_kinds(self):
        cases = [
            ("LINEAR_MMQ", "project", "int8"),
            ("FUSED_RMSNORM_LINEAR_FWHT_Q8_1_MMQ_INT8", "project", "int8"),
            ("FUSED_RMSNORM_LINEAR_FWHT_Q8_1_MMQ_INT8_GATED", "project", "int8"),
            ("FUSED_RMSNORM_LINEAR_GEMM_FP16", "project", "fp16"),
            ("LINEAR", "project-q8_0", "int8"),
            ("LINEAR_GEMM_FP16", "project-q8_0", "fp16"),
        ]
        for kind, name, dtype in cases:
            with self.subTest(kind=kind, name=name):
                trace = _trace(_op(name, kind, 2, byte_count=100_000, flops=40_000_000_000))
                op, = attribute_ops_roofline(PROFILE, trace)["ops"]
                self.assertEqual(op["bottleneck"], "compute")
                self.assertEqual(op["compute_dtype"], dtype)
                self.assertEqual(op["ceiling_pct"], 10 if dtype == "int8" else 20)

    def test_roofline_bandwidth_ops_and_trace_local_projection(self):
        profile = PROFILE | {"measured_fp32_tflops": 25, "measured_dp4a_tops": 25}
        for kind, dtype in (("LINEAR_GEMV_INT8", "dp4a"), ("RMSNORM_Q8_1", "bandwidth"),
                            ("LINEAR_BATCHED_GEMV_INT8", "dp4a"), ("LINEAR_FWHT_Q8_1_GEMV_INT8", "dp4a"),
                            ("KV_FWHT", "transform"), ("HADAMARD", "transform"),
                            ("FUSED_RMSNORM_FWHT_Q8_1", "transform")):
            with self.subTest(kind=kind):
                trace = _trace(_op("op", kind, 4, calls=128, byte_count=12_800_000_000,
                                   working_set_bytes=8 * 1024**2, flops=80_000_000_000))
                op, = attribute_ops_roofline(profile, trace)["ops"]
                self.assertEqual((op["compute_dtype"], op["bottleneck"], op["memory_tier"]),
                                 (dtype, "bandwidth", "l2_candidate"))
                self.assertAlmostEqual(op["ceiling_pct"], 80)
                self.assertAlmostEqual(op["trace_local_gain_pct"], 0)
                self.assertNotIn("projected_e2e_gain_pct", op)
                trace["ops"][0]["working_set_bytes"] = 64 * 1024**2
                hbm, = attribute_ops_roofline(profile, trace)["ops"]
                self.assertEqual((hbm["memory_tier"], hbm["ceiling_pct"]), ("hbm", 320))

        trace = _trace(_op("op", "RMSNORM_Q8_1", 4, byte_count=1_600_000_000))
        self.assertIsNone(attribute_ops_roofline(PROFILE, trace | {"e2e_ms": 10})["ops"][0]["projected_e2e_gain_pct"])
        op, = attribute_ops_roofline(PROFILE, trace | {"e2e_ms": 10, "events_serialized": True})["ops"]
        self.assertAlmostEqual(op["trace_local_gain_pct"], 100)
        self.assertAlmostEqual(op["projected_e2e_gain_pct"], 25)

    def test_roofline_prefers_explicit_compute_class_and_evaluates_legacy_compute(self):
        profile = PROFILE | {"measured_fp32_tflops": 20, "measured_bf16_tc_tflops": 50, "measured_dp4a_tops": 40}
        cases = [
            ("LINEAR_MMQ", "fp32", "fp32", 2),
            ("LINEAR_MMQ", "bf16", "bf16", 0.8),
            ("LINEAR_MMQ", "future_engine", "unknown", None),
            ("GQA_ATTN_BLOCK", None, "unknown", None),
            ("GDN_RECURRENT_BLOCK", None, "unknown", None),
            ("MOE_FFN_BLOCK", None, "mixed", None),
            ("LINEAR_GEMV_INT8", None, "dp4a", 1),
            ("FUSED_RMSNORM_FWHT_Q8_1", None, "transform", 2),
        ]
        for kind, compute_class, expected, ratio in cases:
            with self.subTest(kind=kind, compute_class=compute_class):
                trace = _trace(_op("op", kind, 1, flops=40e9, compute_class=compute_class))
                result = attribute_ops_roofline(profile, trace)
                op, = result["ops"]
                self.assertEqual(op["compute_dtype"], expected)
                self.assertEqual(op["bottleneck"], "compute" if ratio is not None else None)
                self.assertEqual(op["modeled_ref_ratio"], ratio)
                self.assertEqual(result["modeled_ref_ratio"], ratio)

    def test_roofline_uses_fp32_for_mla_even_with_q8_in_the_name(self):
        trace = _trace(_op("mla-q8_0", "MLA_ATTN_BLOCK_SPLITK", 2, byte_count=100_000, flops=40_000_000_000))
        op, = attribute_ops_roofline(PROFILE, trace)["ops"]
        self.assertEqual(op["compute_dtype"], "fp32")
        self.assertIsNone(op["ceiling_pct"])
        op, = attribute_ops_roofline(PROFILE | {"measured_fp32_tflops": 25}, trace)["ops"]
        self.assertEqual((op["bottleneck"], op["ceiling_pct"]), ("compute", 80))

    def test_roofline_keeps_streaming_reads_and_vram_copies_separate(self):
        mib = 1024**2
        copy = {"id": "cuda0.transfer.vram_d2d.profile.144MB", "backend": "cuda", "suite": "transfer",
                "shape": {"bytes": 144 * mib}, "metrics": {"achieved_bandwidth_gbps": 550}}
        read = {"id": "cuda0.cache.read.144MB", "backend": "cuda", "suite": "cache",
                "shape": {"working_set_bytes": 144 * mib}, "metrics": {"achieved_bandwidth_gbps": 530}}
        warm = read | {"shape": {"working_set_bytes": 128 * mib}, "metrics": {"achieved_bandwidth_gbps": 620}}
        benchmark = {
            "hardware": {"devices": [{"backend": "cuda", "index": 0, "l2_cache_bytes": 36 * mib}]},
            "benchmarks": [copy, warm],
        }
        ceilings = extract_hardware_ceilings(benchmark)
        self.assertEqual(ceilings["measured_vram_copy_bw_gbps"], 550)
        self.assertIsNone(ceilings["measured_hbm_bw_gbps"])
        benchmark["benchmarks"].append(read)
        op, = attribute_ops_roofline(benchmark, _trace(_op("gemv", "gemv", 1, byte_count=530_000_000)))["ops"]
        self.assertAlmostEqual(op["hbm_bandwidth_pct"], 100)
        ceilings = extract_hardware_ceilings(PROFILE | {"measured_vram_copy_bw_gbps": 700})
        self.assertEqual((ceilings["measured_hbm_bw_gbps"], ceilings["measured_vram_copy_bw_gbps"]), (1000, 700))

    def test_roofline_skips_unnamed_working_sets(self):
        rows = [
            {"id": "cuda0.cache.read.256MB", "suite": "cache", "shape": [256 * 1024**2]},
            {"id": "cuda0.transfer.vram_d2d.256MB", "suite": "transfer", "shape": {"bytes": None}},
            {"id": "cuda0.cache.read.128MB", "suite": "cache", "shape": {"working_set_bytes": 128 * 1024**2}},
        ]
        report = {"benchmarks": [
            row | {"backend": "cuda", "metrics": {"achieved_bandwidth_gbps": bandwidth}}
            for row, bandwidth in zip(rows, (900, 800, 500))
        ]}
        ceilings = extract_hardware_ceilings(report)
        self.assertEqual(ceilings["measured_hbm_bw_gbps"], 500)
        self.assertIsNone(ceilings["measured_vram_copy_bw_gbps"])

    def test_roofline_keeps_profile_l2_measurement_over_row_alias(self):
        report = {
            "roofline": {"backend": "cuda", "device_index": 0, "measured_l2_bw_gbps": 1200},
            "benchmarks": [{"backend": "cuda", "metrics": {"l2_read_gbps": 2000}}],
        }
        self.assertEqual(extract_hardware_ceilings(report)["l2_read_gbps"], 1200)

    def test_roofline_checks_profile_and_benchmark_uuids(self):
        gpu0 = "00000000-0000-4000-8000-000000000001"
        gpu1 = "00000000-0000-4000-8000-000000000002"
        trace = _trace(_op("op", "gemv", 1)) | {"device_uuid": gpu1, "backend": "cuda"}
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            attribute_ops_roofline(PROFILE | {"backend": "cuda", "device_uuid": gpu0}, trace)
        benchmark = {"hardware": {"devices": [
            {"index": 0, "backend": "cuda", "device_uuid": gpu0},
            {"index": 1, "backend": "cuda", "device_uuid": gpu1},
        ]}, "benchmarks": [
            {"id": f"cuda{i}.cache.read.128MB", "device_index": i, "backend": "cuda", "suite": "cache",
             "shape": {"working_set_bytes": 128 * 1024**2}, "metrics": {"achieved_bandwidth_gbps": bw}}
            for i, bw in ((0, 100), (1, 200))
        ]}
        self.assertEqual(attribute_ops_roofline(benchmark, trace)["hardware"]["measured_hbm_bw_gbps"], 200)
        remapped = attribute_ops_roofline(benchmark, trace | {"device_index": 0})
        self.assertEqual(remapped["hardware"]["measured_hbm_bw_gbps"], 200)
        self.assertEqual(remapped["device_index"], 0)
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            attribute_ops_roofline(benchmark, trace | {"device_uuid": "00000000-0000-4000-8000-000000000003"})

    def test_serialized_inferpeak_report_uses_bound_ceilings_and_legacy_fp32_fallback(self):
        gpu0 = "00000000-0000-4000-8000-000000000001"
        gpu1 = "00000000-0000-4000-8000-000000000002"
        cuda0 = {"backend": "cuda", "device_index": 0, "uuid": gpu0, "device_name": "GPU 0"}
        cuda1 = cuda0 | {"device_index": 1, "uuid": gpu1, "device_name": "GPU 1"}
        cpu = {"backend": "cpu", "device_index": 0, "uuid": "", "device_name": "CPU"}
        timing = {"samples_count": 5, "median": 1, "unit": "us"}
        gemm = {"suite": "gemm", "dtype": "fp32", "status": "pass", "timing": timing}

        def row(device, rate, **extra):
            return gemm | device | {"metrics": {"achieved_tflops": rate}} | extra

        report = {
            "schema_version": "bench_report.v1",
            "hardware": {"devices": [{"backend": d["backend"], "index": d["device_index"], "device_uuid": d["uuid"]}
                                     for d in (cuda0, cuda1, cpu)]},
            "roofline": cuda0 | {"measured_hbm_bw_gbps": 600, "measured_fp32_tflops": 90},
            "roofline_by_device": [
                cuda0 | {"hbm_bw_gbs": 700, "l2_bw_gbs": 2500, "l2_size_bytes": 32 * 1024**2,
                         "l2_size_heuristic": True, "fp16_tflops": 100, "fp32_tflops": 30, "int8_tops": 200},
                cuda1 | {"hbm_bw_gbs": 800, "fp32_tflops": None},
            ],
            "benchmarks": [
                row(cuda0, 150),
                row(cuda0, 500, dtype="fp16", metrics={"achieved_tflops": 500, "compute_path": "tensor_core"}),
                row(cuda1, 25), row(cuda1, 999, uuid=gpu0), row(cuda1, 999, status="fail"),
                row(cuda1, 999, timing=timing | {"samples_count": 0}), row(cpu, 3),
            ],
        }
        trace = _trace(_op("mla", "MLA_ATTN_BLOCK", 2, byte_count=0, flops=40e9))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inferpeak.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            parsed = read_json_object(path)
            ceilings = attribute_ops_roofline(parsed, trace | cuda0)["hardware"]
            self.assertEqual(ceilings["measured_fp16_tc_tflops"], 100)
            self.assertEqual(ceilings["measured_fp32_tflops"], 30)
            self.assertEqual(ceilings["measured_hbm_bw_gbps"], 700)
            self.assertTrue(ceilings["l2_size_heuristic"])
            result = attribute_ops_roofline(parsed, trace | cuda1)
            self.assertIsNone(result["hardware"]["measured_fp32_tflops"])
            self.assertIsNone(result["ops"][0]["modeled_ref_ratio"])
            del parsed["roofline_by_device"][1]["fp32_tflops"]
            self.assertEqual(attribute_ops_roofline(parsed, trace | cuda1)["ops"][0]["modeled_ref_ratio"], 0.8)
            host = attribute_ops_roofline(parsed, trace | cpu)["hardware"]
            self.assertIsNone(host["measured_hbm_bw_gbps"])
            self.assertEqual(host["measured_fp32_tflops"], 3)
            legacy = {k: v for k, v in parsed.items() if k != "roofline_by_device"}
            self.assertEqual(extract_hardware_ceilings(legacy, 0, "cuda", gpu0)["measured_fp32_tflops"], 90)
            legacy["roofline"] = {"measured_fp32_tflops": 999}
            self.assertEqual(extract_hardware_ceilings(legacy, 0, "cuda", gpu0)["measured_fp32_tflops"], 150)

    def test_roofline_handles_extreme_metrics_zero_work_and_overlapping_events(self):
        op = _op("op", "LINEAR_GEMM_FP16", 2, flops=1)
        with self.assertRaisesRegex(ValueError, "exceeds the declared trace total"):
            attribute_ops_roofline(PROFILE, _trace(op) | {"total_ms": 1})
        zero = _op("zero", "rmsnorm", 1, byte_count=0)
        overlap = attribute_ops_roofline(PROFILE, _trace(op, zero) | {"total_ms": 2})
        self.assertEqual([item["time_share_pct"] for item in overlap["ops"]], [100, 50])
        self.assertIsNone(overlap["ops"][1]["modeled_ref_ratio"])
        self.assertAlmostEqual(overlap["modeled_ref_event_time_coverage_pct"], 100 * 2 / 3)
        overlap = attribute_ops_roofline(
            PROFILE, _trace(op, op) | {"total_ms": 2, "e2e_ms": 2, "events_serialized": True},
        )
        for item in overlap["ops"]:
            self.assertIsNone(item["trace_local_gain_pct"])
            self.assertIsNone(item["projected_e2e_gain_pct"])
        extremes = _trace(_op("extreme", "LINEAR_GEMM_FP16", 5e-324, byte_count=1e308, flops=1e308))
        extreme = attribute_ops_roofline(PROFILE, extremes)
        self.assertIsNone(extreme["ops"][0]["achieved_gbps"])
        self.assertIsNone(extreme["ops"][0]["modeled_ref_ratio"])
        diff = diff_ops_roofline(PROFILE, extremes, _trace(op))
        self.assertIsNone(diff["delta_pct"])
        json.dumps([extreme, diff], allow_nan=False)

    def test_roofline_legacy_device_selection_and_cli_override(self):
        trace = _trace(_op("norm", "NORM", 1, backend="cuda"))
        summaries = [
            {"backend": backend, "device_index": index, "hbm_bw_gbs": bandwidth}
            for backend, index, bandwidth in (("cuda", 1, 200), ("vulkan", 1, 300), ("cpu", 0, 20))
        ]
        report = {"roofline_by_device": summaries}
        del trace["backend"]
        self.assertEqual(attribute_ops_roofline(report, trace)["device_index"], 1)
        with self.assertRaisesRegex(ValueError, "No benchmark calibration"):
            attribute_ops_roofline({"roofline_by_device": summaries[1:]}, trace)
        summaries.append({"backend": "cuda", "device_index": 0, "hbm_bw_gbs": 600})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            attribute_ops_roofline(report, trace)
        with self.assertRaisesRegex(ValueError, "conflicting backends"):
            attribute_ops_roofline(report, trace | {"backend": "vulkan"})
        with self.assertRaisesRegex(ValueError, "override conflicts"):
            attribute_ops_roofline(report, trace, backend="cpu")
        del trace["ops"][0]["backend"]
        with self.assertRaisesRegex(ValueError, "no backend or UUID"):
            attribute_ops_roofline(report, trace)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profile, legacy, out = (base / name for name in ("report.json", "trace.json", "out.json"))
            profile.write_text(json.dumps(report), encoding="utf-8")
            legacy.write_text(json.dumps(trace), encoding="utf-8")
            self.assertEqual(main([
                "roofline", "--profile", str(profile), "--trace", str(legacy), "--backend", "vulkan",
                "--device-index", "1", "--out", str(out),
            ]), 0)
            output = read_json_object(out)
            self.assertEqual((output["backend"], output["device_index"], output["hardware"]["measured_hbm_bw_gbps"]),
                             ("vulkan", 1, 300))

    def test_roofline_legacy_calibration_and_l2_provenance(self):
        mib = 1024**2
        timing = {"samples_count": 5, "unit": "ns", "median": 1500}

        def row(backend, id, suite, *, dtype="", shape=None, **metrics):
            return {"backend": backend, "device_index": 0, "status": "pass", "timing": timing, "id": id,
                    "suite": suite, "dtype": dtype, "shape": shape, "metrics": metrics}

        report = {"schema_version": "bench_report.v1", "hardware": {"devices": [
            {"backend": "vulkan", "index": 0, "l2_cache_bytes": 32 * mib, "l2_size_heuristic": True},
        ]}, "benchmarks": [
            row("vulkan", "vk0.cache.read.4MB", "cache", shape={"working_set_bytes": 4 * mib}, achieved_bandwidth_gbps=900),
            row("vulkan", "vk0.cache.read.64MB", "cache", shape={"working_set_bytes": 64 * mib}, achieved_bandwidth_gbps=300),
            row("vulkan", "vk0.launch.single_submit", "launch"),
            row("cpu", "cpu0.launch.barrier_200x_amort", "launch"),
            row("cpu", "cpu0.transfer.profile_ddr", "transfer", shape={"bytes": 64 * mib}, achieved_bandwidth_gbps=30),
            row("cpu", "cpu0.transfer.memcpy.64MB", "transfer", shape={"bytes": 64 * mib}, achieved_bandwidth_gbps=22),
            row("cuda", "cuda0.gemm.profile.fp16", "gemm", dtype="fp16", compute_path="tensor_core", achieved_tflops=42),
            row("cuda", "cuda0.gemm.sweep.fp16", "gemm", dtype="fp16", compute_path="tensor_core", achieved_tflops=64),
            row("cuda", "cuda0.gemm.profile.int8", "gemm", dtype="int8", compute_path="tensor_core", achieved_tflops=84),
            row("cuda", "cuda0.gemm.sweep.int8", "gemm", dtype="int8", compute_path="tensor_core", achieved_tflops=128),
        ]}
        vk = extract_hardware_ceilings(report, backend="vulkan")
        self.assertEqual((vk["measured_hbm_bw_gbps"], vk["launch_floor_us"]), (300, 1.5))
        self.assertEqual((vk["l2_size_source"], vk["empirical_l2_bytes"], vk["heuristic_l2_bytes"]), ("empirical", 4 * mib, 32 * mib))
        cpu = extract_hardware_ceilings(report, backend="cpu")
        self.assertEqual((cpu["measured_hbm_bw_gbps"], cpu["launch_floor_us"]), (44, 1.5))
        cuda = extract_hardware_ceilings(report, backend="cuda")
        self.assertEqual((cuda["measured_fp16_tc_tflops"], cuda["measured_int8_tc_tflops"]), (42, 84))
        report["roofline_by_device"] = [
            {"backend": "vulkan", "device_index": 0, "hbm_bw_gbs": None, "l2_bw_gbs": None, "dp4a_tops": 11,
             "l2_size_bytes": 32 * mib, "l2_size_source": "heuristic", "heuristic_l2_bytes": 32 * mib},
        ]
        vk = extract_hardware_ceilings(report, backend="vulkan")
        self.assertEqual((vk["l2_size_source"], vk["measured_dp4a_tops"]), ("heuristic", 11))
        self.assertIsNone(vk["measured_hbm_bw_gbps"])
        self.assertIsNone(vk["l2_read_gbps"])

    def test_roofline_withholds_mixed_traffic_and_uses_the_strongest_bound(self):
        profile = PROFILE | {"launch_floor_us": 1.5, "measured_fp32_tflops": 20, "l2_read_gbps": None}
        bandwidth = _op("norm", "NORM", 0.002, byte_count=1_800_000)
        mixed = _op("experts", "MOE_FFN_BLOCK", 0.001, compute_class="mixed", execution="cuda_cpu_moe")
        ple = _op("ple", "LINEAR", 0.001, compute_class="fp32", execution="cublas_fp32", flops=1e6)
        measured, moe, unknown_ple = attribute_ops_roofline(profile, _trace(bandwidth, mixed, ple))["ops"]
        self.assertEqual((measured["bottleneck"], measured["ceiling_pct"]), ("bandwidth", 90))
        self.assertEqual(measured["launch_ref_ratio"], 0.75)
        self.assertEqual(measured["trace_local_gain_pct"], 0)
        for field in ("memory_tier", "hbm_bandwidth_pct", "achieved_gbps", "modeled_ref_ratio", "trace_local_gain_pct"):
            self.assertIsNone(moe[field])
        self.assertIsNone(unknown_ple["modeled_ref_ratio"])

    def test_roofline_diff_keeps_dispatches_and_sums_logical_operator_time(self):
        causal = _op("gqa", "GQA_ATTN_BLOCK", 1, compute_class="fp32", execution="causal")
        online = causal | {"execution": "online", "compute_class": "fp16", "total_ms": 2}
        trace = _trace(causal, online)
        result = diff_ops_roofline(PROFILE, trace, trace)
        self.assertEqual({row["base_execution"] for row in result["ops"]}, {"online", "causal"})
        self.assertTrue(all(row["speedup"] == 1 for row in result["ops"]))
        transition = diff_ops_roofline(PROFILE, trace, _trace(causal, online | {"execution": "mma", "total_ms": 1.5}))
        self.assertEqual((transition["ops"][0]["base_execution"], transition["ops"][0]["target_execution"]), ("online", "mma"))
        self.assertEqual(transition["logical_ops"], [{"name": "gqa", "base_ms": 3, "target_ms": 2.5, "delta_ms": -0.5}])

    def test_markdown_cells_keep_report_names_literal(self):
        name = "\\|\r\n<script>[a](https://example.com) **bold** `code` &lt;"
        trace = _trace(_op(name, "gemv", 1))
        layer = {"layer": 0, "op": name, "sample": [1], "norm_l2": 1, "mean": 1, "max_abs": 1}
        result = compare_layer_traces({"layers": [layer]}, {"layers": [layer]})
        reports = (
            (format_roofline_markdown(attribute_ops_roofline(PROFILE, trace)), 1),
            (format_roofline_diff_markdown(diff_ops_roofline(PROFILE, trace, trace)), 1),
            (format_engine_diff_markdown(result | {"mode": "trace-diff"}), 2),
        )
        for markdown, index in reports:
            row = next(line for line in markdown.splitlines() if "&#124;" in line)
            cell = row.split("|")[index].strip()
            self.assertNotIn("<", cell)
            self.assertNotIn("[", cell)
            self.assertEqual(html.unescape(cell), name.replace("\r\n", " "))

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

    def test_layertrace_rejects_invalid_norms_and_overflowing_differences(self):
        row = {"layer": 0, "op": "layer_out", "sample": [1], "norm_l2": 1, "mean": 1, "max_abs": 1}
        cases = (
            ({"norm_l2": 0}, {}, "zero_reference_norm", "norm_rel_diff"),
            ({}, {"norm_l2": 0}, "zero_target_norm", "norm_rel_diff"),
            ({}, {"norm_l2": -1}, "negative_norm", "norm_rel_diff"),
            ({}, {"norm_l2": float("inf")}, "nonfinite_norm", "norm_rel_diff"),
            ({}, {"norm_l2": 10**400}, "nonfinite_norm", "norm_rel_diff"),
            ({}, {"sample": [10**400]}, "nonfinite_sample", "sample_rel_l2"),
            ({}, {"mean": 10**400}, "nonfinite_mean", "mean_abs_diff"),
            ({"norm_l2": 5e-324}, {"norm_l2": 1e308}, "nonfinite_norm_ratio", "norm_rel_diff"),
            ({"sample": [1e308]}, {"sample": [-1e308]}, "nonfinite_sample_metric", "sample_rel_l2"),
            ({"mean": 1e308}, {"mean": -1e308}, "nonfinite_mean_abs_diff", "mean_abs_diff"),
        )
        for a, b, reason, missing in cases:
            with self.subTest(reason=reason):
                result = compare_layer_traces({"layers": [row | a]}, {"layers": [row | b]})
                self.assertFalse(result["matched"])
                self.assertEqual(result["first_diverging_layer"]["reason"], reason)
                self.assertIsNone(result["first_diverging_layer"][missing])
                json.dumps(result, allow_nan=False)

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
