import json
import os
import struct
import subprocess
from unittest.mock import patch

import pytest

from kernprobe.cli import main
from kernprobe.engine_audit import _passkey_result, build_passkey_prompt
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


def test_roofline_uses_per_call_bytes_and_working_set_override():
    mib = 1024**2
    repeated = _op("small", "gemv", 3, calls=100, byte_count=400 * mib)
    explicit = {**repeated, "name": "large", "working_set_bytes": 64 * mib}
    result = attribute_ops_roofline(PROFILE, _trace(repeated, explicit))
    small, large = result["ops"]
    assert small["bytes_per_call"] == large["bytes_per_call"] == 4 * mib
    assert small["memory_tier"] == "l2_candidate"
    assert large["memory_tier"] == "hbm"
    assert "empirical_l2_bytes" in small["estimate_note"]
    assert "| Bytes/call |" in format_roofline_markdown(result)
    with pytest.raises(ValueError, match="Invalid calls"):
        attribute_ops_roofline(PROFILE, _trace({**repeated, "calls": 0}))


@pytest.mark.parametrize(("kind", "name", "dtype"), [
    ("LINEAR_MMQ", "project", "int8"),
    ("LINEAR", "project-q8_0", "int8"),
    ("RMSNORM_Q8_1", "norm", "int8"),
    ("LINEAR_GEMM_FP16", "project-q8_0", "fp16"),
    ("GQA_ATTN_BLOCK", "attn-q8_0", "fp16"),
    ("GDN_RECURRENT_BLOCK", "recurrent-q8_0", "fp16"),
])
def test_roofline_compute_ceiling_for_modern_op_kinds(kind, name, dtype):
    trace = _trace(_op(name, kind, 2, byte_count=100_000, flops=40_000_000_000))
    op, = attribute_ops_roofline(PROFILE, trace)["ops"]
    assert op["bottleneck"] == "compute"
    assert op["compute_dtype"] == dtype
    assert op["ceiling_pct"] == (10 if dtype == "int8" else 20)


def test_roofline_diff_pairs_kernel_changes_and_orders_by_impact(tmp_path):
    base = _trace(_op("proj", "LINEAR", 15), _op("norm", "rmsnorm", 2), _op("removed", "norm", 1))
    target = _trace(
        _op("proj", "LINEAR_MMQ", 6, flops=600_000_000_000), _op("norm", "rmsnorm", 6), _op("new", "norm", 1),
    )
    result = diff_ops_roofline(PROFILE, base, target)
    assert result["base_ms"] == 18
    assert result["target_ms"] == 13
    assert result["speedup"] == pytest.approx(18 / 13)
    assert result["delta_pct"] == pytest.approx(-5 / 18 * 100)
    assert [row["delta_ms"] for row in result["ops"]] == [-9, 4, 1, -1]
    proj, norm, added, removed = result["ops"]
    assert proj["speedup"] == 2.5
    assert proj["bottleneck_shift"] == "bandwidth → compute"
    assert proj["base_ceiling_pct"] is not None
    assert proj["target_ceiling_pct"] == 50
    assert norm["verdict"] == "regression"
    assert added["base_ms"] == removed["target_ms"] == 0
    assert added["speedup"] is None and removed["speedup"] is None

    profile_path, base_path, target_path, out, md = [
        tmp_path / name for name in ("profile.json", "base.json", "target.json", "diff.json", "diff.md")
    ]
    for path, data in ((profile_path, PROFILE), (base_path, base), (target_path, target)):
        path.write_text(json.dumps(data), encoding="utf-8")
    assert main([
        "roofline-diff", "--profile", str(profile_path), "--base", str(base_path), "--target", str(target_path),
        "--out", str(out), "--md", str(md),
    ]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == result
    report = md.read_text(encoding="utf-8")
    assert "**improvement**" in report and "**regression**" in report
    assert report.index("| proj |") < report.index("| norm |")


@pytest.mark.parametrize(("kv_type", "fa_args"), [("q8_0", []), ("f16", ["--fa"])])
def test_engine_diff_cli_passes_parity_flags_without_opening_windows(tmp_path, kv_type, fa_args):
    fusionrt, llama, model, profile, out = [
        tmp_path / name for name in ("fusionrt.exe", "llama-completion.exe", "test.gguf", "GPU profile %1.json", "diff.json")
    ]
    fusionrt.touch()
    llama.touch()
    model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    fusion_output = (
        "prompt_toks=5 gen_toks=4 prefill_tok/s=800 decode_tok/s=220\n"
        "output_ids: 1 2 3\noutput_text: passkey\n"
    )
    timings = "common_perf_print: eval time = 20.0 ms / 4 runs (5.00 ms per token, 200 tokens per second)\n"
    with patch("kernprobe.engine_audit.subprocess.run", side_effect=[
        subprocess.CompletedProcess([], 0, fusion_output, ""),
        subprocess.CompletedProcess([], 0, "passkey\n\n", timings),
    ]) as run:
        assert main([
            "engine-diff", "--fusionrt", str(fusionrt), "--llama", str(llama), "--model", str(model),
            "--prompt", "find the key", "--kv-type", kv_type, "--max-seq", "32768", "--profile", str(profile),
            "--out", str(out), *fa_args,
        ]) == 0
    fusion_call, llama_call = run.call_args_list
    for call in (fusion_call, llama_call):
        assert call.kwargs["creationflags"] == NO_WINDOW
    fr_args, llama_args = fusion_call.args[0], llama_call.args[0]
    for args, expected in (
        (fr_args, {"--kv-type": kv_type, "--max-seq": "32768", "--profile": str(profile)}),
        (llama_args, {"-fa": "on", "-ctk": kv_type, "-ctv": kv_type, "-c": "32768"}),
    ):
        for flag, value in expected.items():
            assert args[args.index(flag) + 1] == value
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["exact_match"]
    assert result["speedup_factor"] == pytest.approx(1.1)


def test_external_runner_suppresses_windows_console():
    with patch("kernprobe.runners.subprocess.run", return_value=subprocess.CompletedProcess(
        [], 0, "timestamp_period_ns=2.0\nvk_ticks=1500\nvk_ticks=2000\n", "",
    )) as run:
        assert ExternalCliRunner("probe.exe").run()["timing"]["median"] == 3.5
    assert run.call_args.kwargs["creationflags"] == NO_WINDOW


def test_passkey_prompt_is_deterministic_and_contains_the_needle_at_midpoint():
    prompt, passkey = build_passkey_prompt(8192, seed=7, passkey="135790")
    assert build_passkey_prompt(8192, seed=7, passkey="135790") == (prompt, passkey)
    words = prompt.split()
    assert len(words) == 8192
    assert abs(words.index("135790.") - len(words) / 2) <= 16
    assert prompt.count("135790") == 1
    assert build_passkey_prompt(8192, seed=8, passkey=passkey)[0] != prompt
    assert build_passkey_prompt(8192, seed=7)[1] == build_passkey_prompt(32768, seed=7)[1]


@pytest.mark.parametrize(("output", "passed"), [(" 042680\n", True), ("0426800", False), ("The key is 042680", False)])
def test_passkey_verdict_requires_exact_answer(output, passed):
    response = {"usage": {"prompt_tokens": 8192, "completion_tokens": 4}, "choices": [{"text": output}]}
    log = "prompt_tokens=8192 prefilled_tokens=8190 cached_tokens=2 prefill_ms=1000\r\n"
    result = _passkey_result(response, log, 1020, "042680")
    assert result["passed"] == passed
    assert result["prefill_tok/s"] == 8190
    assert result["decode_tok/s"] == 200


def test_longctx_cli_reports_each_length_and_kv_dtype_with_mocked_server(tmp_path):
    fusionrt, model, profile, out, md = [
        tmp_path / name for name in ("fusionrt.exe", "test.gguf", "profile.json", "audit.json", "audit.md")
    ]
    fusionrt.touch()
    model.touch()
    prompts = {}
    launches = []

    def request(_port, route, _timeout, payload=None):
        if route == "/health":
            return {"status": "ok"}
        assert route == "/v1/completions"
        cmd, kwargs = launches[-1]
        kv_type = cmd[cmd.index("--kv-type") + 1]
        prompt = payload["prompt"]
        length = len(prompt.split())
        prompts[kv_type, length] = prompt
        failed = kv_type == "q8_0" and length == 32768
        kwargs["stdout"].write(
            f"prompt_tokens={length} prefilled_tokens={length} cached_tokens=0 prefill_ms=0.0001\r\n".encode()
        )
        return {"choices": [{"text": "135791" if failed else "135790"}],
                "usage": {"prompt_tokens": length, "completion_tokens": 4}}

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
        assert main([
            "longctx-audit", "--fusionrt", str(fusionrt), "--model", str(model), "--lengths", "8192,32768",
            "--kv-types", "f16,q8_0", "--max-seq", "40000", "--profile", str(profile), "--seed", "7",
            "--passkey", "135790", "--out", str(out), "--md", str(md),
        ]) == 1
        assert proc.kill.call_count == 2
    assert len(launches) == 2
    for (cmd, kwargs), kv_type in zip(launches, ("f16", "q8_0")):
        assert cmd[1] == "serve"
        assert kwargs["creationflags"] == NO_WINDOW
        assert cmd[cmd.index("--max-seq") + 1] == "40000"
        assert cmd[cmd.index("--profile") + 1] == str(profile)
        assert cmd[cmd.index("--kv-type") + 1] == kv_type
    for length in (8192, 32768):
        assert prompts["f16", length] == prompts["q8_0", length]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert not result["passed"]
    assert [(row["length"], row["kv_type"], row["passed"]) for row in result["runs"]] == [
        (8192, "f16", True), (8192, "q8_0", True), (32768, "f16", True), (32768, "q8_0", False),
    ]
    report = md.read_text(encoding="utf-8")
    assert "Prefill tok/s" in report and "Estimated decode tok/s" in report
    assert "PASS" in report and "**FAIL**" in report
