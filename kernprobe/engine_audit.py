"""Differential audits of model activations and engine generation."""

from __future__ import annotations

import math
import os
import re
import shutil
import struct
import subprocess
from itertools import zip_longest
from pathlib import Path
from typing import Any

from kernprobe.schema import read_json_object

ENGINE_DIFF_MODES = ("vs-llama", "fused-vs-unfused", "trace-diff")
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
    if not all(math.isfinite(tol) and tol >= 0 for tol in (rel_l2_tol, max_abs_tol)):
        raise ValueError("Trace tolerances must be finite and nonnegative")
    layers_a, layers_b = trace_a.get("layers"), trace_b.get("layers")
    if not isinstance(layers_a, list) or not isinstance(layers_b, list):
        raise ValueError("Both traces must contain a layers array")

    layers = []
    for index, (a, b) in enumerate(zip_longest(layers_a, layers_b)):
        layer = a if a is not None else b
        row = {
            "index": index, "layer": layer["layer"], "op": layer["op"],
            "sample_rel_l2": None, "sample_max_abs": None, "norm_rel_diff": None,
        }
        reason = None
        if a is None or b is None:
            reason = "missing_layer"
        elif (a["layer"], a["op"]) != (b["layer"], b["op"]):
            reason = "layer_or_op_mismatch"
            row.update(target_layer=b["layer"], target_op=b["op"])
        else:
            sample_a, sample_b = a.get("sample"), b.get("sample")
            if sample_a is not None and sample_b is not None:
                if len(sample_a) != len(sample_b):
                    reason = "sample_length_mismatch"
                elif not all(math.isfinite(value) for sample in (sample_a, sample_b) for value in sample):
                    reason = "nonfinite_sample"
                elif sample_a:
                    row["sample_rel_l2"] = math.dist(sample_a, sample_b) / max(math.hypot(*sample_a), 1e-12)
                    row["sample_max_abs"] = max(abs(x - y) for x, y in zip(sample_a, sample_b))
            norm_a, norm_b = a.get("norm_l2"), b.get("norm_l2")
            if norm_a is not None and norm_b is not None:
                if math.isfinite(norm_a) and math.isfinite(norm_b):
                    row["norm_rel_diff"] = abs(norm_b - norm_a) / max(abs(norm_a), 1e-12)
                else:
                    reason = reason or "nonfinite_norm"
            if any(
                (row[key] or 0) > tolerance
                for key, tolerance in (
                    ("sample_rel_l2", rel_l2_tol), ("sample_max_abs", max_abs_tol), ("norm_rel_diff", rel_l2_tol)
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


def _gguf_has_chatml(model: Path) -> bool:
    # fusionrt applies ChatML only when both control tokens are in the vocabulary.
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with model.open("rb") as stream:
        def unpack(fmt: str) -> tuple:
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

        def read_string() -> bytes:
            length, = unpack("<Q")
            if length > 16 * 1024 * 1024:
                raise ValueError("GGUF metadata string is too large")
            return stream.read(length)

        try:
            magic, version, _, fields = unpack("<4sIQQ")
            if magic != b"GGUF" or version not in (2, 3):
                raise ValueError("Expected a little-endian GGUF v2 or v3 model")
            for _ in range(fields):
                key = read_string()
                kind, = unpack("<I")
                count = 1
                if kind == 9:
                    kind, count = unpack("<IQ")
                if kind == 8:
                    if key == b"tokenizer.ggml.tokens":
                        markers = {b"<|im_start|>", b"<|im_end|>"}
                        for _ in range(count):
                            markers.discard(read_string())
                            if not markers:
                                return True
                        return False
                    for _ in range(count):
                        length, = unpack("<Q")
                        stream.seek(length, os.SEEK_CUR)
                else:
                    stream.seek(scalar_sizes[kind] * count, os.SEEK_CUR)
        except (struct.error, KeyError, OverflowError) as exc:
            raise ValueError("Invalid GGUF tokenizer metadata") from exc
    return False


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=180)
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
    return result


def _phase_speedup(candidate: dict, baseline: dict, phase: str) -> float | None:
    rate_a = candidate["metrics"].get(f"{phase}_tok/s", 0)
    rate_b = baseline["metrics"].get(f"{phase}_tok/s", 0)
    return rate_a / rate_b if rate_a > 0 and rate_b > 0 and math.isfinite(rate_a) and math.isfinite(rate_b) else None


def run_engine_diff(
    *,
    mode: str = "vs-llama",
    fusionrt: str | Path | None = None,
    llama: str | Path | None = None,
    model: str | Path | None = None,
    prompt: str | None = None,
    steps: int = 16,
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

    def executable(name: str | Path) -> str:
        path = Path(shutil.which(os.fspath(name)) or name).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Executable not found: {name}")
        if os.name == "nt" and path.suffix.lower() in {".bat", ".cmd"}:
            raise ValueError("Pass a native engine executable")
        return str(path)

    model_path = Path(model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model}")
    command = [executable(fusionrt), "run", "--model", str(model_path), "--prompt", prompt, "--steps", str(steps)]
    if mode == "vs-llama":
        llama_exe = executable(llama or "llama-completion")
        llama_prompt = prompt
        if _gguf_has_chatml(model_path):
            llama_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        candidate = _run_fusionrt([*command, "--chatml"])
        proc = _run([
            llama_exe, "-m", str(model_path), "-ngl", "99", "-no-cnv", "--no-display-prompt",
            "--simple-io", "--no-escape", "--perf", "-p", llama_prompt, "-n", str(steps),
            "--temp", "0", "--seed", "42",
        ])
        baseline = {
            "metrics": parse_llama_timings(proc.stderr),
            "output_text": proc.stdout.removesuffix("\n\n").removesuffix(" [end of text]\n"),
        }
        text_a, text_b = candidate["output_text"], baseline["output_text"]
        common = len(os.path.commonprefix((text_a, text_b)))
        comparison = {
            "exact_match": text_a == text_b,
            "common_prefix_chars": common,
            "common_prefix_ratio": common / max(len(text_a), len(text_b)) if text_a or text_b else 1.0,
        }
        runs = {"fusionrt": candidate, "llama": baseline}
    else:
        candidate = _run_fusionrt(command)
        baseline = _run_fusionrt([*command, "--unfused"])
        ids_a, ids_b = candidate["output_ids"], baseline["output_ids"]
        index = next((i for i, (a, b) in enumerate(zip_longest(ids_a, ids_b)) if a != b), None)
        comparison = {"exact_match": index is None, "first_diverging_token_idx": index}
        runs = {"fused": candidate, "unfused": baseline}
    prefill = _phase_speedup(candidate, baseline, "prefill")
    decode = _phase_speedup(candidate, baseline, "decode")
    return {
        "mode": mode, "model": model_path.name, "steps": steps, **runs, **comparison,
        "prefill_delta_pct": (prefill - 1) * 100 if prefill is not None else None,
        "decode_delta_pct": (decode - 1) * 100 if decode is not None else None,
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
            "", "| Layer | Op | Sample relative L2 | Sample max abs | Norm relative diff | Status |",
            "| ---: | --- | ---: | ---: | ---: | --- |",
        ])
        for row in result["layers"]:
            op = str(row["op"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {row['layer']} | {op} | {fmt(row['sample_rel_l2'])} | {fmt(row['sample_max_abs'])} | "
                f"{fmt(row['norm_rel_diff'])} | {row['reason'] or 'pass'} |"
            )
    else:
        lines.extend(["| Metric | Result |", "| --- | ---: |",
                      f"| Exact match | {'yes' if result['exact_match'] else 'no'} |"])
        if result["mode"] == "vs-llama":
            lines.append(f"| Common text prefix | {result['common_prefix_ratio']:.1%} |")
        else:
            index = result["first_diverging_token_idx"]
            lines.append(f"| First diverging token index | {index if index is not None else '—'} |")
        lines.extend([
            f"| Prefill throughput delta | {fmt(result['prefill_delta_pct'], '%')} |",
            f"| Decode throughput delta | {fmt(result['decode_delta_pct'], '%')} |",
            f"| Decode speedup | {fmt(result['speedup_factor'], '×')} |",
        ])
    return "\n".join(lines) + "\n"
