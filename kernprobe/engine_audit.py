"""Differential audits of model activations and engine generation."""

from __future__ import annotations

import http.client
import json
import math
import os
import random
import re
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from typing import Any

from kernprobe.markdown import literal_cell
from kernprobe.model_files import gguf_has_chatml as _gguf_has_chatml
from kernprobe.receipt import first_token_divergence, format_token_divergence
from kernprobe.runners import find_native_executable
from kernprobe.schema import finite_number, read_json_object

ENGINE_DIFF_MODES = ("vs-llama", "fused-vs-unfused", "trace-diff")
AUDIT_KV_TYPES = ("f16", "q8_0")
_FUSIONRT_KV = re.compile(r'([a-zA-Z0-9_:/]+)=("[^"]*"|\S+)')
_LLAMA_PERF = re.compile(
    r"\b(?:common_perf_print|llama_perf_context_print|llama_print_timings):\s*(prompt eval|eval) time\s*="
    r"\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs)"
    r"(?:\s*\([^\n]*?,\s*([\d.]+)\s*tokens per second)?",
)


def compare_layer_traces(
    trace_a: dict, trace_b: dict, rel_l2_tol: float = 1e-2, max_abs_tol: float = 1e-2
) -> dict:
    """Locate the first discrepancy in ordered (layer, op) records, using A as reference."""
    if not all((value := finite_number(tol)) is not None and value >= 0 for tol in (rel_l2_tol, max_abs_tol)):
        raise ValueError("Trace tolerances must be finite and nonnegative")
    layers_a, layers_b = trace_a.get("layers"), trace_b.get("layers")
    if not isinstance(layers_a, list) or not isinstance(layers_b, list) or not layers_a or not layers_b:
        raise ValueError("Both traces must contain a nonempty layers array")

    layers = []
    for index, (a, b) in enumerate(zip_longest(layers_a, layers_b)):
        layer = a if a is not None else b
        row = {
            "index": index, "layer": layer["layer"], "op": layer["op"],
            "sample_rel_l2": None, "sample_max_abs": None, "norm_rel_diff": None,
            "mean_abs_diff": None, "max_abs_diff": None,
        }
        reason = None
        if a is None or b is None:
            reason = "missing_layer"
        elif (a["layer"], a["op"]) != (b["layer"], b["op"]):
            reason = "layer_or_op_mismatch"
            row.update(target_layer=b["layer"], target_op=b["op"])
        else:
            sample_a, sample_b = a.get("sample"), b.get("sample")
            if not sample_a or not sample_b:
                reason = "missing_sample"
            elif len(sample_a) != len(sample_b):
                reason = "sample_length_mismatch"
            else:
                values_a, values_b = ([finite_number(value) for value in sample] for sample in (sample_a, sample_b))
                if None in values_a or None in values_b:
                    reason = "nonfinite_sample"
                else:
                    sample_norm = math.hypot(*values_a)
                    distance = math.dist(values_a, values_b)
                    max_abs = max(abs(x - y) for x, y in zip(values_a, values_b))
                    row["sample_max_abs"] = finite_number(max_abs)
                    if not all(math.isfinite(value) for value in (sample_norm, distance, max_abs)):
                        reason = "nonfinite_sample_metric"
                    elif sample_norm == 0 and distance != 0:
                        reason = "zero_reference_sample_norm"
                    else:
                        relative = distance / sample_norm if sample_norm else 0.0
                        row["sample_rel_l2"] = finite_number(relative)
                        if row["sample_rel_l2"] is None:
                            reason = "nonfinite_sample_metric"
            norm_a, norm_b = a.get("norm_l2"), b.get("norm_l2")
            if norm_a is None or norm_b is None:
                reason = reason or "missing_norm_l2"
            elif (norm_a := finite_number(norm_a)) is None or (norm_b := finite_number(norm_b)) is None:
                reason = reason or "nonfinite_norm"
            elif norm_a < 0 or norm_b < 0:
                reason = reason or "negative_norm"
            elif norm_a == 0 and norm_b != 0:
                reason = reason or "zero_reference_norm"
            elif norm_a != 0 and norm_b == 0:
                reason = reason or "zero_target_norm"
            else:
                relative = abs(norm_b - norm_a) / norm_a if norm_a else 0.0
                if math.isfinite(relative):
                    row["norm_rel_diff"] = relative
                else:
                    reason = reason or "nonfinite_norm_ratio"
            for key, delta in (("mean", "mean_abs_diff"), ("max_abs", "max_abs_diff")):
                x, y = a.get(key), b.get(key)
                if x is None or y is None:
                    reason = reason or f"missing_{key}"
                elif (x := finite_number(x)) is None or (y := finite_number(y)) is None:
                    reason = reason or f"nonfinite_{key}"
                else:
                    difference = abs(x - y)
                    if math.isfinite(difference):
                        row[delta] = difference
                    else:
                        reason = reason or f"nonfinite_{delta}"
            if any(
                (row[key] or 0) > tolerance
                for key, tolerance in (
                    ("sample_rel_l2", rel_l2_tol), ("sample_max_abs", max_abs_tol), ("norm_rel_diff", rel_l2_tol),
                    ("mean_abs_diff", max_abs_tol), ("max_abs_diff", max_abs_tol),
                )
            ):
                reason = reason or "tolerance_exceeded"
        row.update(passed=reason is None, reason=reason)
        layers.append(row)
    first = next((row for row in layers if not row["passed"]), None)
    return {
        "model_a": trace_a.get("model"), "model_b": trace_b.get("model"),
        "rel_l2_tol": rel_l2_tol, "max_abs_tol": max_abs_tol,
        "matched": first is None, "first_diverging_layer": first, "layers": layers,
    }


def parse_fusionrt_run_output(stdout: str, *, preserve_text: bool = False) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    output_ids: list[int] = []
    output_text = ""
    lines = stdout.split("\n") if preserve_text else stdout.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("output_text:"):
            prefix = line[len("output_text:") :]
            if preserve_text:
                text = "\n".join([prefix.removeprefix(" ")] + lines[idx + 1 :])
                output_text = text.removesuffix("\n")
            else:
                output_text = "\n".join([prefix.lstrip(" ")] + lines[idx + 1 :]).rstrip("\r\n")
            break
        if line.startswith("output_ids:"):
            parts = line[len("output_ids:") :].split()
            output_ids = [int(x) for x in parts if preserve_text or x.lstrip("-").isdigit()]
        elif "decode_tok/s=" in line:
            for key, raw in _FUSIONRT_KV.findall(line):
                value = raw.strip('"')
                if key in ("prompt_toks", "gen_toks"):
                    metrics[key] = int(float(value))
                elif key in ("prefill_ms", "prefill_tok/s", "decode_ms", "decode_tok/s"):
                    metrics[key] = float(value)
                else:
                    metrics[key] = value
    return {"metrics": metrics, "output_ids": output_ids, "output_text": output_text}


def parse_llama_timings(stderr: str) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    for phase, ms, tokens, rate in _LLAMA_PERF.findall(stderr):
        phase = "prefill" if phase == "prompt eval" else "decode"
        duration, count = float(ms), int(tokens)
        metrics[f"{phase}_ms"] = duration
        metrics[f"{phase}_toks"] = count
        if duration > 0:
            metrics[f"{phase}_tok/s"] = float(rate) if rate else count * 1000 / duration
    return metrics


def format_engine_prompt(model: Path, prompt: str, chatml: bool) -> str:
    if chatml and model.suffix.lower() == ".gguf" and _gguf_has_chatml(model):
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return prompt


def _executable(name: str | Path) -> str:
    if Path(name).suffix.lower() in {".bat", ".cmd"}:
        raise ValueError("Pass a native engine executable")
    path = find_native_executable(name)
    if path is None:
        raise FileNotFoundError(f"Native executable not found: {name}")
    return str(path)


def _model_path(model: str | Path) -> Path:
    path = Path(model).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {model}")
    return path


def _fusionrt_options(
    kv_type: str | None, max_seq: int | None, profile: str | Path | None, *,
    spec_mtp: bool = False, slots: int | None = None,
) -> list[str]:
    if kv_type is not None and kv_type not in AUDIT_KV_TYPES:
        raise ValueError("KV type must be f16 or q8_0")
    if max_seq is not None and (type(max_seq) is not int or max_seq < 1):
        raise ValueError("max_seq must be a positive integer")
    options = []
    if slots is not None and (type(slots) is not int or slots < 1):
        raise ValueError("slots must be a positive integer")
    for flag, value in (("--kv-type", kv_type), ("--max-seq", max_seq), ("--profile", profile), ("--slots", slots)):
        if value is not None:
            options.extend([flag, str(value)])
    if spec_mtp:
        options.append("--spec-mtp")
    return options


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        command, capture_output=True, encoding="utf-8", errors="replace", timeout=180,
        creationflags=_creationflags(),
    )
    if proc.returncode:
        detail = (proc.stderr.strip() or proc.stdout.strip())[-2000:]
        raise RuntimeError(f"{Path(command[0]).name} exited with {proc.returncode}: {detail}")
    return proc


def _run_fusionrt(command: list[str]) -> dict[str, Any]:
    stdout = _run(command).stdout
    header, text_marker, _ = stdout.partition("\noutput_text:")
    if not any(line.startswith("output_ids:") for line in header.splitlines()):
        raise RuntimeError("fusionrt did not report output_ids")
    result = parse_fusionrt_run_output(stdout, preserve_text=True)
    if not result["metrics"] or not text_marker:
        raise RuntimeError("fusionrt did not report generation text and timings")
    prompt, generated = (result["metrics"].get(key) for key in ("prompt_toks", "gen_toks"))
    ids = result["output_ids"]
    if prompt is None or generated is None or prompt < 0 or generated < 0 or len(ids) != prompt + generated:
        raise RuntimeError("fusionrt output IDs do not match the reported prompt and generation lengths")
    result["prompt_ids"] = ids[:prompt]
    result["generated_ids"] = ids[prompt:]
    return result


def _phase_speedup(candidate: dict, baseline: dict, phase: str) -> float | None:
    rate_a = candidate["metrics"].get(f"{phase}_tok/s", 0)
    rate_b = baseline["metrics"].get(f"{phase}_tok/s", 0)
    if not all(math.isfinite(rate) and rate > 0 for rate in (rate_a, rate_b)):
        return None
    ratio = rate_a / rate_b
    return ratio if math.isfinite(ratio) else None


def _speedup_delta_pct(speedup: float | None) -> float | None:
    delta = (speedup - 1) * 100 if speedup is not None else None
    return delta if delta is not None and math.isfinite(delta) else None


def run_engine_diff(
    *,
    mode: str = "vs-llama",
    fusionrt: str | Path | None = None,
    llama: str | Path | None = None,
    model: str | Path | None = None,
    prompt: str | None = None,
    steps: int = 16,
    kv_type: str | None = None,
    max_seq: int | None = None,
    profile: str | Path | None = None,
    fa: bool = False,
    spec_mtp: bool = False,
    slots: int | None = None,
    trace_a: dict | str | Path | None = None,
    trace_b: dict | str | Path | None = None,
) -> dict:
    """Compare real engine runs, or compare two supplied activation traces offline."""
    if mode == "trace-diff":
        if trace_a is None or trace_b is None:
            raise ValueError("trace-diff requires both trace_a and trace_b")
        a = trace_a if isinstance(trace_a, dict) else read_json_object(trace_a)
        b = trace_b if isinstance(trace_b, dict) else read_json_object(trace_b)
        return {"mode": mode, **compare_layer_traces(a, b)}
    if mode not in ENGINE_DIFF_MODES:
        raise ValueError(f"Unknown engine diff mode: {mode}")
    if not fusionrt or not model or prompt is None or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"{mode} requires fusionrt, model, prompt and positive integer steps")

    model_path = _model_path(model)
    command = [
        _executable(fusionrt), "run", "--model", str(model_path), "--prompt", prompt, "--steps", str(steps),
        *_fusionrt_options(kv_type, max_seq, profile, spec_mtp=spec_mtp, slots=slots),
    ]
    if mode == "vs-llama":
        llama_exe = _executable(llama or "llama-completion")
        llama_prompt = prompt
        if _gguf_has_chatml(model_path):
            llama_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        candidate = _run_fusionrt([*command, "--chatml"])
        llama_command = [
            llama_exe, "-m", str(model_path), "-ngl", "99", "-no-cnv", "--no-display-prompt",
            "--simple-io", "--no-escape", "--perf", "-p", llama_prompt, "-n", str(steps),
            "--temp", "0", "--seed", "42",
        ]
        if fa or kv_type == "q8_0":
            llama_command.extend(["-fa", "on"])
        if kv_type is not None:
            llama_command.extend(["-ctk", kv_type, "-ctv", kv_type])
        if max_seq is not None:
            llama_command.extend(["-c", str(max_seq)])
        proc = _run(llama_command)
        baseline = {
            "metrics": parse_llama_timings(proc.stderr),
            "output_text": proc.stdout.removesuffix("\n\n").removesuffix(" [end of text]\n"),
        }
        text_a, text_b = candidate["output_text"], baseline["output_text"]
        common = len(os.path.commonprefix((text_a, text_b)))
        comparison = {
            "exact_match": text_a == text_b,
            "comparison_kind": "text",
            "common_prefix_chars": common,
            "common_prefix_ratio": common / max(len(text_a), len(text_b)) if text_a or text_b else 1.0,
        }
        runs = {"fusionrt": candidate, "llama": baseline}
    else:
        candidate = _run_fusionrt(command)
        baseline = _run_fusionrt([*command, "--unfused"])
        ids_a, ids_b = candidate["generated_ids"], baseline["generated_ids"]
        committed = first_token_divergence(ids_b, ids_a, sequence="committed")
        prompt_diff = first_token_divergence(baseline["prompt_ids"], candidate["prompt_ids"], sequence="prompt")
        prompt_match = prompt_diff is None
        failure = "zero_generated_tokens" if not ids_a or not ids_b else "prompt_ids_mismatch" if not prompt_match else None
        comparison = {
            "exact_match": failure is None and committed is None, "comparison_kind": "generated_token_ids",
            "prompt_ids_match": prompt_match, "failure_reason": failure,
            "first_diverging_token_idx": committed["index"] if committed else None,
            "first_token_divergence": prompt_diff or committed,
        }
        runs = {"fused": candidate, "unfused": baseline}
    prefill = _phase_speedup(candidate, baseline, "prefill")
    decode = _phase_speedup(candidate, baseline, "decode")
    return {
        "mode": mode, "model": model_path.name, "steps": steps, **runs, **comparison,
        "prefill_delta_pct": _speedup_delta_pct(prefill),
        "decode_delta_pct": _speedup_delta_pct(decode),
        "speedup_factor": decode,
    }


def format_engine_diff_markdown(result: dict) -> str:
    def fmt(value: float | None, suffix: str = "") -> str:
        return "—" if value is None else f"{value:.4g}{suffix}"

    lines = [f"# Engine diff ({result['mode']})", ""]
    if result["mode"] == "trace-diff":
        first = result["first_diverging_layer"]
        lines.append(f"First divergence at trace index **{first['index']}**." if first else "Traces match within tolerance.")
        lines.extend([
            "", "| Layer | Op | Sample relative L2 | Sample max abs | Norm relative diff | Mean diff | Max abs diff | Status |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for row in result["layers"]:
            op = literal_cell(row["op"])
            lines.append(
                f"| {row['layer']} | {op} | {fmt(row['sample_rel_l2'])} | {fmt(row['sample_max_abs'])} | "
                f"{fmt(row['norm_rel_diff'])} | {fmt(row['mean_abs_diff'])} | {fmt(row['max_abs_diff'])} | "
                f"{row['reason'] or 'pass'} |"
            )
    else:
        match_kind = "Text" if result["mode"] == "vs-llama" else "Generated token ID"
        lines.extend(["| Metric | Result |", "| --- | ---: |",
                      f"| {match_kind} exact match | {'yes' if result['exact_match'] else 'no'} |"])
        if result["mode"] == "vs-llama":
            lines.append(f"| Common text prefix | {result['common_prefix_ratio']:.1%} |")
        else:
            index = result["first_diverging_token_idx"]
            lines.append(f"| First diverging token index | {index if index is not None else '—'} |")
            if result["failure_reason"]:
                lines.append(f"| Failure reason | {result['failure_reason']} |")
        lines.extend([
            f"| Prefill throughput delta | {fmt(result['prefill_delta_pct'], '%')} |",
            f"| Decode throughput delta | {fmt(result['decode_delta_pct'], '%')} |",
            f"| Decode speedup | {fmt(result['speedup_factor'], '×')} |",
        ])
        if divergence := result.get("first_token_divergence"):
            lines.extend(["", format_token_divergence(divergence).rstrip()])
    return "\n".join(lines) + "\n"


def build_passkey_prompt(
    length: int, *, seed: int = 42, passkey: str | None = None, needle_depth: float = 0.5,
) -> tuple[str, str]:
    """Place a deterministic passkey halfway through a word-based prompt estimate."""
    if type(length) is not int or length < 1:
        raise ValueError("Prompt length must be a positive integer")
    if not 0 <= needle_depth <= 1:
        raise ValueError("Needle depth must be between 0 and 1")
    if passkey is None:
        passkey = str(random.Random(seed).randrange(100_000, 1_000_000))
    if not passkey or any(char.isspace() for char in passkey):
        raise ValueError("The passkey must be nonempty and contain no whitespace")
    intro = "Remember the passkey hidden in the following text."
    needle = f"The passkey is {passkey}. Remember it."
    question = "What is the passkey? Answer with only the passkey.\nAnswer:"
    count = max(0, length - len(f"{intro} {needle} {question}".split()))
    words = "river road tree bird lamp book stone grass cloud field rain hill wind leaf sea sun".split()
    filler = random.Random(f"{seed}:passkey-filler").choices(words, k=count)
    midpoint = int(count * needle_depth)
    prompt = "\n".join((intro, " ".join(filler[:midpoint]), needle, " ".join(filler[midpoint:]), question))
    return prompt, passkey


class _PromptContextError(RuntimeError):
    def __init__(self, actual_tokens: int, max_seq: int, detail: str):
        super().__init__(detail)
        self.actual_tokens = actual_tokens
        self.max_seq = max_seq


def _request_fusionrt(port: int, route: str, timeout: float, payload: dict | None = None) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", route)
        else:
            connection.request("POST", route, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.load(response)
        if response.status != 200:
            detail = result.get("error", {}).get("message", response.reason)
            if response.status == 400:
                match = re.fullmatch(r"Prompt \((\d+) tokens\) exceeds model context \((\d+)\)", detail)
                if match:
                    raise _PromptContextError(int(match[1]), int(match[2]), detail)
            raise RuntimeError(f"fusionrt HTTP {response.status}: {detail}")
        return result
    finally:
        connection.close()


def _wait_for_fusionrt(proc: subprocess.Popen, port: int, log: Any) -> dict:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log.seek(0)
            detail = log.read().decode("utf-8", errors="replace").strip()[-2000:]
            raise RuntimeError(f"fusionrt serve exited with {proc.returncode}: {detail}")
        try:
            health = _request_fusionrt(port, "/health", 1)
            if health.get("status") == "ok":
                return health
        except (OSError, http.client.HTTPException):
            time.sleep(0.1)
    raise TimeoutError("fusionrt did not become ready")


def _passkey_result(response: dict, log_text: str, elapsed_ms: float, passkey: str) -> dict:
    fields = [
        dict(_FUSIONRT_KV.findall(line)) for line in log_text.splitlines()
        if "prompt_tokens=" in line and "prefill_ms=" in line
    ]
    if not fields:
        raise RuntimeError("fusionrt did not report prefill timings")
    row = fields[-1]
    usage = response["usage"]
    prompt_tokens = int(row["prompt_tokens"])
    if prompt_tokens != _prompt_token_count(response):
        raise RuntimeError("fusionrt prefill timings did not match the response")
    prefilled_tokens = int(row.get("prefilled_tokens", prompt_tokens - int(row.get("cached_tokens", 0))))
    cached_tokens = prompt_tokens - prefilled_tokens
    if prefilled_tokens < 0 or cached_tokens < 0 or int(row.get("cached_tokens", cached_tokens)) != cached_tokens:
        raise RuntimeError("fusionrt reported inconsistent prefill token counts")
    prefill_ms = float(row["prefill_ms"])
    if not math.isfinite(prefill_ms) or prefill_ms < 0:
        raise RuntimeError("fusionrt reported invalid prefill timing")
    generated = usage["completion_tokens"]
    output = response["choices"][0]["text"]
    engine_decode = "decode_ms" in row or "decode_tok/s" in row
    decode_ms = float(row["decode_ms"]) if "decode_ms" in row else None
    if decode_ms is None and not engine_decode and elapsed_ms > prefill_ms:
        decode_ms = elapsed_ms - prefill_ms
    decode_rate = float(row["decode_tok/s"]) if "decode_tok/s" in row else (
        generated * 1000 / decode_ms if decode_ms is not None and decode_ms > 0 else None
    )
    prefill_rate = prefilled_tokens * 1000 / prefill_ms if prefill_ms > 0 else None
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in (decode_ms, decode_rate, prefill_rate)):
        raise RuntimeError("fusionrt reported invalid prefill or decode timing")
    return {
        "passed": output.strip() == passkey, "output_text": output,
        "prompt_toks": prompt_tokens, "prefilled_toks": prefilled_tokens, "gen_toks": generated,
        "prefilled_tokens": prefilled_tokens, "cached_tokens": cached_tokens,
        "prefill_scope": "prefix_reuse" if cached_tokens else "cold",
        "prefill_tok/s": prefill_rate,
        "decode_ms": decode_ms, "decode_tok/s": decode_rate,
        "decode_timing_source": "engine" if engine_decode else "request_estimate",
        **{key: int(row[key]) for key in ("spec_proposed", "spec_accepted") if key in row},
    }


@contextmanager
def _serve_longctx(engine: str, model: Path, options: list[str]):
    with socket.socket() as local_socket:
        local_socket.bind(("127.0.0.1", 0))
        port = local_socket.getsockname()[1]
    command = [engine, "serve", "--model", str(model), "--host", "127.0.0.1", "--port", str(port), *options]
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=_creationflags(),
    ) as proc:
        try:
            yield port, log, _wait_for_fusionrt(proc, port, log)
        finally:
            if proc.poll() is None:
                proc.kill()


def _prompt_token_count(response: dict) -> int:
    actual = response["usage"]["prompt_tokens"]
    if type(actual) is not int or actual < 1:
        raise ValueError("fusionrt reported an invalid prompt token count")
    return actual


def _calibrate_passkey(port: int, target: int, seed: int, passkey: str, depth: float) -> tuple[str, int]:
    lower, upper = 0, None
    words = target
    best = None
    for _ in range(12):
        prompt, _ = build_passkey_prompt(words, seed=seed, passkey=passkey, needle_depth=depth)
        try:
            response = _request_fusionrt(port, "/v1/completions", 900, {
                "prompt": prompt, "max_tokens": 0, "temperature": 0,
            })
            actual = _prompt_token_count(response)
        except _PromptContextError as exc:
            actual = exc.actual_tokens

        if actual < 1:
            raise ValueError("fusionrt reported an invalid prompt token count")
        if actual == target:
            return prompt, actual
        # Prefer the closest prompt reaching the tier. Keep the best short prompt for diagnostics.
        score = (actual < target, abs(actual - target))
        if best is None or score < best[0]:
            best = (score, prompt, actual)
        if actual < target:
            lower = words
        else:
            upper = words
        estimate = max(1, round(words * target / actual))
        if upper is None:
            words = max(lower + 1, estimate)
        elif upper - lower > 1:
            words = min(upper - 1, max(lower + 1, estimate))
            if words in (lower + 1, upper - 1) and upper - lower > 2:
                words = (lower + upper) // 2
        else:
            break
    return best[1], best[2]


def run_longctx_audit(
    *,
    fusionrt: str | Path,
    model: str | Path,
    lengths: tuple[int, ...] = (8192, 32768),
    kv_types: tuple[str, ...] = AUDIT_KV_TYPES,
    max_seq: int | None = None,
    profile: str | Path | None = None,
    seed: int = 42,
    passkey: str | None = None,
    steps: int = 16,
    needle_depths: tuple[float, ...] = (0.5,),
    spec_mtp: bool = False,
    slots: int | None = None,
) -> dict:
    """Calibrate prompts once, then measure each KV dtype with identical inputs and capacity."""
    if not lengths or not kv_types or type(steps) is not int or steps < 1:
        raise ValueError("Provide lengths, KV types and positive integer steps")
    if any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("Prompt length must be a positive integer")
    if not needle_depths or any(not 0 <= depth <= 1 for depth in needle_depths):
        raise ValueError("Needle depths must be between 0 and 1")
    tiers = list(dict.fromkeys((length, depth) for length in lengths for depth in needle_depths))
    _, key = build_passkey_prompt(1, seed=seed, passkey=passkey)
    for kv_type in kv_types:
        _fusionrt_options(kv_type, max_seq, profile, spec_mtp=spec_mtp, slots=slots)
    model_path = _model_path(model)
    engine = _executable(fusionrt)
    engine_errors = (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError, IndexError)
    prompts: dict[tuple[int, float], tuple[str, int]] = {}
    calibration_errors: dict[tuple[int, float], str] = {}
    try:
        # An over-capacity response includes the exact token count before running any model kernels.
        with _serve_longctx(engine, model_path, _fusionrt_options(kv_types[0], 1, profile)) as (port, _, _):
            for tier in tiers:
                try:
                    prompts[tier] = _calibrate_passkey(port, tier[0], seed, key, tier[1])
                except engine_errors as exc:
                    calibration_errors[tier] = str(exc)
    except engine_errors as exc:
        calibration_errors.update((tier, str(exc)) for tier in tiers if tier not in prompts)

    context = max_seq if max_seq is not None else max((actual for _, actual in prompts.values()), default=max(lengths)) + steps
    rows = []
    for kv_type in kv_types:
        pending = []
        for target, depth in tiers:
            prompt, actual = prompts.get((target, depth), ("", None))
            row = {
                "length": target, "target_tokens": target, "actual_tokens": actual,
                "prompt_words": len(prompt.split()), "kv_type": kv_type, "passkey": key,
                "max_seq": context, "needle_depth": depth, "passed": False,
            }
            rows.append(row)
            if (target, depth) in calibration_errors:
                row["error"] = f"Prompt calibration failed: {calibration_errors[target, depth]}"
            elif actual < target:
                row["error"] = f"Calibrated prompt fell short of tier ({actual} < {target} tokens)"
            elif actual + steps > context:
                row["error"] = f"Prompt needs {actual + steps} tokens including generation, context is {context}"
            else:
                pending.append((prompt, row))
        if not pending:
            continue

        try:
            options = _fusionrt_options(kv_type, context, profile, spec_mtp=spec_mtp, slots=slots)
            with _serve_longctx(engine, model_path, options) as (port, log, health):
                effective_context = health.get("max_seq", context)
                if effective_context != context:
                    for _, row in pending:
                        row["max_seq"] = effective_context
                    raise ValueError(f"Engine context {effective_context} differs from the common capacity {context}")
                for prompt, row in pending:
                    log.seek(0, os.SEEK_END)
                    log_start = log.tell()
                    start = time.monotonic()
                    try:
                        response = _request_fusionrt(port, "/v1/completions", 900, {
                            "prompt": prompt, "max_tokens": steps, "temperature": 0,
                        })
                        elapsed_ms = (time.monotonic() - start) * 1000
                        actual = _prompt_token_count(response)
                        calibrated = row["actual_tokens"]
                        row["actual_tokens"] = actual
                        if actual != calibrated:
                            raise ValueError(f"Engine counted {actual} prompt tokens after calibration measured {calibrated}")
                        log.seek(log_start)
                        row.update(_passkey_result(
                            response, log.read().decode("utf-8", errors="replace"), elapsed_ms, key,
                        ))
                    except _PromptContextError as exc:
                        row.update(actual_tokens=exc.actual_tokens, max_seq=exc.max_seq, error=str(exc))
                    except engine_errors as exc:
                        row["error"] = str(exc)
        except engine_errors as exc:
            for _, row in pending:
                if not row["passed"] and "error" not in row:
                    row["error"] = str(exc)

    order = {tier: index for index, tier in enumerate(tiers)}
    rows.sort(key=lambda row: order[row["length"], row["needle_depth"]])
    return {
        "model": model_path.name, "max_seq": context, "seed": seed, "steps": steps,
        "passed": all(row["passed"] for row in rows), "runs": rows,
        "decode_estimate": "Legacy logs estimate decode from request time minus prefill, including HTTP and tokenization overhead.",
    }


def format_longctx_audit_markdown(result: dict) -> str:
    def value(row: dict, key: str) -> str:
        metric = row.get(key)
        return f"{metric:.4g}" if metric is not None else "—"

    lines = [
        "# Long-context passkey audit", "",
        f"Model {result['model']}, requested context capacity {result['max_seq']:,} tokens, seed {result['seed']}.",
        result["decode_estimate"], "",
        "| Target tokens | Actual tokens | Needle depth | KV type | Prefilled | Cache reuse | Prefill tok/s | Decode tok/s | Decode timing | Verdict |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in result["runs"]:
        verdict = "PASS" if row["passed"] else "**FAIL**"
        detail = row.get("error")
        if detail:
            clean_detail = literal_cell(detail)
            verdict += f" ({clean_detail})"
        lines.append(
            f"| {row['target_tokens']:,} | {row['actual_tokens'] if row['actual_tokens'] is not None else '—'} | "
            f"{row['needle_depth']:.0%} | {row['kv_type']} | {row.get('prefilled_tokens', '—')} | {row.get('cached_tokens', '—')} | "
            f"{value(row, 'prefill_tok/s')} | {value(row, 'decode_tok/s')} | {row.get('decode_timing_source', '—')} | {verdict} |"
        )
    return "\n".join(lines) + "\n"
