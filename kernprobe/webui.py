"""Unified local WebUI server orchestrating kernprobe, inferpeak, fusionrt, and llama.cpp."""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import ssl
import subprocess
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from kernprobe import __version__
from kernprobe.engine_audit import format_engine_prompt, parse_fusionrt_run_output, parse_llama_timings
from kernprobe.model_files import is_gguf_projector
from kernprobe.roofline import attribute_ops_roofline, extract_hardware_ceilings
from kernprobe.runners import find_companion_executable
from kernprobe.schema import finite_number, loads_strict_json, read_json_object, utc_now_iso, validate_report
from kernprobe.selftest.suite import run_fault_injection_suite
from kernprobe.suite import cuda_launch_environment, run_suite_stages
from kernprobe.telemetry import collect_hardware_info

STATIC_DIR = Path(__file__).resolve().parent / "ui_static"
_MAX_REQUEST_BYTES = 1024 * 1024
_MAX_HTTP_HANDLERS = 16
_REQUEST_TIMEOUT_S = 5
_TOKEN_PLACEHOLDER = b"__KERNPROBE_REQUEST_TOKEN__"
_NONCE_PLACEHOLDER = b"__KERNPROBE_SCRIPT_NONCE__"

_LLAMA_BENCH_ROW = re.compile(
    r"^\|(?:[^|]*\|)*\s*((?:pp|tg)\d+)\s*\|\s*(\d+(?:\.\d+)?)(?=\s|\|)"
)
_FUSIONRT_BENCH_ROW = re.compile(r"^\s*((?:pp|tg)\d+)\s+median=(\d+(?:\.\d+)?)(?=\s|$)", re.MULTILINE)


@dataclass
class UiConfig:
    data_dir: Path
    inferpeak_exe: Path | None = None
    fusionrt_exe: Path | None = None
    llama_completion_exe: Path | None = None
    llama_bench_exe: Path | None = None
    device_index: int | None = None


def build_ui_config(
    data_dir: str | None = None,
    inferpeak: str | None = None,
    fusionrt: str | None = None,
    llama_dir: str | None = None,
    device_index: int | None = None,
) -> UiConfig:
    env_data = os.environ.get("KERNPROBE_DATA_DIR")
    if data_dir:
        resolved_data = Path(data_dir)
    elif env_data:
        resolved_data = Path(env_data)
    else:
        resolved_data = Path.cwd() / "suite_out"

    resolved_llama_dir = llama_dir or os.environ.get("LLAMA_BIN_DIR")
    llama_directory = Path(resolved_llama_dir) if resolved_llama_dir else None

    return UiConfig(
        data_dir=resolved_data,
        inferpeak_exe=find_companion_executable("inferpeak", inferpeak),
        fusionrt_exe=find_companion_executable("fusionrt", fusionrt),
        llama_completion_exe=find_companion_executable("llama-completion", directory=llama_directory),
        llama_bench_exe=find_companion_executable("llama-bench", directory=llama_directory),
        device_index=device_index,
    )


def _model_roots(data_dir: Path) -> tuple[Path, ...]:
    search_roots = [data_dir / "models"]
    env_models = os.environ.get("KERNPROBE_MODELS_DIR")
    if env_models:
        search_roots.append(Path(env_models))
    return tuple(dict.fromkeys(root.resolve() for root in search_roots))


def discover_public_models(data_dir: Path, *, roots: tuple[Path, ...] | None = None) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen: set[Path] = set()
    search_roots = _model_roots(data_dir) if roots is None else roots
    for root in search_roots:
        if not root.exists():
            continue
        for ext in ("*.gguf", "*.safetensors"):
            for fp in sorted(root.rglob(ext)):
                fp = fp.resolve()
                if not any(fp.is_relative_to(allowed) for allowed in search_roots):
                    continue
                if fp in seen or not fp.is_file() or is_gguf_projector(fp):
                    continue
                seen.add(fp)
                models.append(
                    {
                        "name": fp.name,
                        "kind": "gguf" if fp.suffix.lower() == ".gguf" else "safetensors",
                        "path": str(fp),
                        "size_mb": round(fp.stat().st_size / (1024 * 1024), 1),
                    }
                )
    return models


def parse_fusionrt_bench_model_output(stdout: str) -> dict[str, float | bool | int | None]:
    result = {phase: float(rate) for phase, rate in _FUSIONRT_BENCH_ROW.findall(stdout)}
    header = next((line for line in stdout.splitlines() if line.startswith("model=") and " backend=" in line), "")
    graph = re.search(r"\bgraph=(true|false)\b", header)
    reps = re.search(r"\breps=(\d+)\b", header)
    return {**result, "graph": graph[1] == "true" if graph else None, "reps": int(reps[1]) if reps else None}


def parse_llama_bench_output(stdout: str) -> dict[str, float]:
    results: dict[str, float] = {}
    for line in stdout.splitlines():
        m = _LLAMA_BENCH_ROW.match(line.strip())
        if m:
            results[m.group(1)] = float(m.group(2))
    return results


def _read_json_if_valid(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not path.exists():
        return None, ["missing"]
    try:
        data = read_json_object(path)
        errs = validate_report(data)
        return (None if errs else data), errs
    except Exception as exc:
        return None, [str(exc)]


def _snapshot_metrics(
    data_dir: Path, selftest: dict | None, race: dict | None, chat: dict | None,
) -> dict[str, dict]:
    metrics: dict[str, dict] = {}

    def record(name: str, value: Any, unit: str, higher_is_better: bool, context: Any = None) -> None:
        if finite_number(value) is not None:
            metrics[name] = {
                "value": value, "unit": unit, "higher_is_better": higher_is_better, "context": context,
            }

    for tool, filename in (("inferpeak", "inferpeak.json"), ("fusionrt", "fusionrt_bench.json")):
        report, _ = _read_json_if_valid(data_dir / filename)
        if report is None:
            continue
        for row in report.get("benchmarks", []):
            if row.get("status", "pass") != "pass":
                continue
            name = f"{tool} · {row['id']}"
            timing, measured = row.get("timing") or {}, row.get("metrics") or {}
            record(f"{name} · median", timing.get("median"), timing.get("unit", ""), False)
            for key, unit in (
                ("achieved_bandwidth_gbps", "GB/s"), ("achieved_tflops", "TFLOP/s"),
                ("speedup_vs_baseline", "×"), ("decode_tok_per_s", "tok/s"),
            ):
                record(f"{name} · {key}", measured.get(key), unit, True)
    try:
        profile = read_json_object(data_dir / "device_profile.json")
        ceilings = extract_hardware_ceilings(profile)
    except (FileNotFoundError, ValueError):
        ceilings = {}
    if ceilings:
        for key, unit, higher in (
            ("measured_hbm_bw_gbps", "GB/s", True), ("measured_fp16_tc_tflops", "TFLOP/s", True),
            ("measured_int8_tc_tflops", "TFLOP/s", True), ("launch_floor_us", "µs", False),
        ):
            record(f"inferpeak · {key}", ceilings[key], unit, higher)
    if selftest and selftest["total"]:
        record("selftest · pass rate", selftest["passed"] / selftest["total"] * 100, "%", True)
    for run in (race or {}).get("runs", []):
        for phase in ("prefill", "decode"):
            rate = run.get(f"{phase}_tok_per_s")
            if rate:
                record(f"{run['engine']} · {phase}", rate, "tok/s", True,
                       [race["model"], *[run.get(key) for key in ("pp", "tg", "reps", "prompt_kind", "graph")]])
    if chat:
        for engine in ("fusionrt", "llama"):
            for phase in ("prefill", "decode"):
                record(f"{engine} · chat {phase}", chat[engine].get(f"{phase}_tok/s"), "tok/s", True, chat["context"])
    return metrics


def _diff_snapshots(base: dict, target: dict) -> dict:
    old, new = base["metrics"], target["metrics"]
    if not isinstance(old, dict) or not isinstance(new, dict):
        raise ValueError("Snapshot metrics must be objects")
    deltas = []
    for metric in sorted(old.keys() | new.keys()):
        a, b = old.get(metric), new.get(metric)
        value_a, value_b = (a["value"] if a is not None else None), (b["value"] if b is not None else None)
        numeric_a, numeric_b = finite_number(value_a), finite_number(value_b)
        if (a is not None and numeric_a is None) or (b is not None and numeric_b is None):
            raise ValueError(f"History metric {metric!r} requires finite numeric values")
        delta_pct = speedup_pct = regression_pct = None
        if a is None or b is None:
            status = "added" if a is None else "removed"
        elif any(a[field] != b[field] for field in ("unit", "higher_is_better", "context")):
            status = "incomparable"
        else:
            if numeric_a:
                change = numeric_b - numeric_a
                relative = change / abs(numeric_a) if math.isfinite(change) else (
                    numeric_b / abs(numeric_a) - math.copysign(1, numeric_a)
                )
                delta_pct = finite_number(relative * 100)
            if value_a == value_b:
                status = "unchanged"
            else:
                status = "improved" if (value_b > value_a) == a["higher_is_better"] else "regression"
            if delta_pct is not None:
                speedup_pct = abs(delta_pct) if status == "improved" else 0.0
                regression_pct = abs(delta_pct) if status == "regression" else 0.0
        deltas.append({
            "metric": metric, "unit": (b or a)["unit"], "base": value_a, "target": value_b,
            "delta_pct": delta_pct, "speedup_pct": speedup_pct, "regression_pct": regression_pct, "status": status,
        })
    return {"base": base["id"], "target": target["id"], "deltas": deltas}


@dataclass
class JobRecord:
    job_id: str
    kind: str
    status: str = "running"
    started_at: float = field(default_factory=time.perf_counter)
    elapsed_ms: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None


class UiState:
    """Thread-safe state + job executor backing the WebUI HTTP endpoints."""

    def __init__(self, cfg: UiConfig) -> None:
        self.cfg = cfg
        self.request_token = secrets.token_urlsafe(32)
        self._model_roots = _model_roots(cfg.data_dir)
        self._lock = threading.Lock()
        self._suite_lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._last_selftest: dict[str, Any] | None = None
        self._last_race: dict[str, Any] | None = None
        self._last_chat: dict[str, Any] | None = None

    def roofline(self) -> dict:
        trace = read_json_object(self.cfg.data_dir / "fusionrt_ops_trace.json")
        try:
            profile = read_json_object(self.cfg.data_dir / "device_profile.json")
        except FileNotFoundError:
            profile, errors = _read_json_if_valid(self.cfg.data_dir / "inferpeak.json")
            if profile is None:
                if errors == ["missing"]:
                    raise
                raise ValueError("Inferpeak benchmark report failed validation")
        return attribute_ops_roofline(profile, trace)

    def save_snapshot(self, label: str) -> dict:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Snapshot label is required")
        with self._lock:
            selftest, race, chat = self._last_selftest, self._last_race, self._last_chat
        snapshot = {
            "id": uuid.uuid4().hex, "timestamp": datetime.now(UTC).isoformat(), "label": label.strip(),
            "metrics": _snapshot_metrics(self.cfg.data_dir, selftest, race, chat),
        }
        history = self.cfg.data_dir / "history"
        history.mkdir(parents=True, exist_ok=True)
        path = history / f"{snapshot['id']}.json"
        temp = path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return snapshot

    def list_snapshots(self) -> list[dict]:
        snapshots = []
        for path in (self.cfg.data_dir / "history").glob("*.json"):
            try:
                snapshot = read_json_object(path)
                if snapshot["id"] == path.stem and all(isinstance(snapshot[key], str) for key in ("label", "timestamp")):
                    snapshots.append({key: snapshot[key] for key in ("id", "label", "timestamp")})
            except (FileNotFoundError, ValueError, KeyError):
                continue
        return sorted(snapshots, key=lambda item: item["timestamp"], reverse=True)

    def diff_history(self, base: str, target: str) -> dict:
        if not all(re.fullmatch(r"[0-9a-f]{32}", item) for item in (base, target)):
            raise ValueError("Valid base and target snapshot IDs are required")
        history = self.cfg.data_dir / "history"
        return _diff_snapshots(read_json_object(history / f"{base}.json"), read_json_object(history / f"{target}.json"))

    def snapshot_state(self) -> dict[str, Any]:
        ip_data, ip_errs = _read_json_if_valid(self.cfg.data_dir / "inferpeak.json")
        fr_data, fr_errs = _read_json_if_valid(self.cfg.data_dir / "fusionrt_bench.json")
        hw = collect_hardware_info(self.cfg.device_index or 0)
        models = discover_public_models(self.cfg.data_dir, roots=self._model_roots)

        with self._lock:
            selftest = self._last_selftest
            last_race = self._last_race
            active_jobs = [
                {
                    "job_id": j.job_id,
                    "kind": j.kind,
                    "status": j.status,
                    "elapsed_ms": round(
                        j.elapsed_ms if j.status != "running" else (time.perf_counter() - j.started_at) * 1000.0, 1
                    ),
                    "error": j.error,
                }
                for j in list(self._jobs.values())[-8:]
            ]

        return {
            "version": __version__,
            "generated_at": utc_now_iso(),
            "data_dir": str(self.cfg.data_dir),
            "device_index": self.cfg.device_index,
            "tools": {
                "inferpeak": str(self.cfg.inferpeak_exe) if self.cfg.inferpeak_exe else None,
                "fusionrt": str(self.cfg.fusionrt_exe) if self.cfg.fusionrt_exe else None,
                "llama_completion": str(self.cfg.llama_completion_exe) if self.cfg.llama_completion_exe else None,
                "llama_bench": str(self.cfg.llama_bench_exe) if self.cfg.llama_bench_exe else None,
            },
            "hardware": hw,
            "models": models,
            "inferpeak": {"valid": not ip_errs, "errors": ip_errs, "report": ip_data},
            "fusionrt": {"valid": not fr_errs, "errors": fr_errs, "report": fr_data},
            "selftest": selftest,
            "last_race": last_race,
            "jobs": active_jobs,
        }

    def start_job(self, kind: str, fn: Any) -> str:
        job_id = uuid.uuid4().hex[:10]
        rec = JobRecord(job_id=job_id, kind=kind)
        with self._lock:
            self._jobs[job_id] = rec

        def _worker() -> None:
            try:
                res = fn()
                with self._lock:
                    rec.status = "done"
                    rec.elapsed_ms = round((time.perf_counter() - rec.started_at) * 1000.0, 1)
                    rec.result = res
            except Exception as exc:
                with self._lock:
                    rec.status = "error"
                    rec.elapsed_ms = round((time.perf_counter() - rec.started_at) * 1000.0, 1)
                    rec.error = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            return {
                "job_id": rec.job_id,
                "kind": rec.kind,
                "status": rec.status,
                "elapsed_ms": round(
                    rec.elapsed_ms if rec.status != "running" else (time.perf_counter() - rec.started_at) * 1000.0, 1
                ),
                "result": rec.result,
                "error": rec.error,
            }

    def run_suite_sync(self, quick: bool = True, include_selftest: bool = True) -> dict[str, Any]:
        with self._suite_lock:
            return self._run_suite(quick, include_selftest)

    def _run_suite(self, quick: bool, include_selftest: bool) -> dict[str, Any]:
        result, errors = run_suite_stages(
            self.cfg.data_dir, self.cfg.inferpeak_exe, self.cfg.fusionrt_exe,
            quick=quick, include_selftest=include_selftest, device_index=self.cfg.device_index,
        )
        if "selftest" in result:
            st = result["selftest"]
            with self._lock:
                self._last_selftest = st
            result["selftest"] = {key: st[key] for key in ("passed", "total", "all_passed")}
        if errors:
            raise RuntimeError("; ".join(errors))
        return result

    def run_selftest_sync(self) -> dict[str, Any]:
        st = run_fault_injection_suite(include_triton=True, include_vulkan=True)
        with self._lock:
            self._last_selftest = st
        return st

    def _resolve_model(self, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Model path is required")
        model = Path(value.strip()).resolve()
        if not any(model.is_relative_to(root) for root in self._model_roots):
            raise ValueError("Model path is outside the configured model roots")
        if not model.is_file():
            raise FileNotFoundError(f"Model file not found: {model}")
        if is_gguf_projector(model):
            raise ValueError("Select a GGUF language model instead of a multimodal projector")
        return str(model)

    def chat_compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.cfg.fusionrt_exe:
            raise RuntimeError("fusionrt executable not found")
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty")
        model_path = self._resolve_model(payload.get("model_path"))

        backend = str(payload.get("backend", "cuda"))
        if backend not in ("cuda", "vulkan"):
            backend = "cuda"
        steps = max(1, min(512, int(payload.get("steps", 64))))
        use_graph = bool(payload.get("graph", True))
        use_chatml = bool(payload.get("chatml", True))
        ignore_eos = bool(payload.get("ignore_eos", False))
        run_llama = bool(payload.get("run_llama", True))
        engine_prompt = format_engine_prompt(Path(model_path), prompt, use_chatml)

        fr_cmd = [
            str(self.cfg.fusionrt_exe),
            "run",
            "--backend",
            backend,
            "--model",
            model_path,
            "--prompt",
            engine_prompt,
            "--steps",
            str(steps),
        ]
        profile = self.cfg.data_dir / "device_profile.json"
        profile_path = profile if profile.is_file() and backend == "cuda" else None
        cuda_env = cuda_launch_environment(self.cfg.device_index, profile_path) if backend == "cuda" or run_llama else None
        if backend == "cuda":
            fr_cmd.append("--graph" if use_graph else "--no-graph")
            if profile_path:
                fr_cmd.extend(["--profile", str(profile_path)])
        if ignore_eos:
            fr_cmd.append("--ignore-eos")

        t0 = time.perf_counter()
        fr_proc = subprocess.run(
            fr_cmd, env=cuda_env if backend == "cuda" else None, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        fr_wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if fr_proc.returncode != 0:
            raise RuntimeError(f"fusionrt failed ({fr_proc.returncode}): {fr_proc.stderr or fr_proc.stdout}")
        fr_parsed = parse_fusionrt_run_output(fr_proc.stdout)

        res: dict[str, Any] = {
            "fusionrt": {
                "backend": backend,
                "wall_ms": fr_wall_ms,
                **fr_parsed,
            },
            "llama": None,
            "parity": None,
        }
        llama_metrics: dict[str, float | int] = {}

        if run_llama and self.cfg.llama_completion_exe:
            lc_cmd = [
                str(self.cfg.llama_completion_exe),
                "-m",
                model_path,
                "-ngl",
                "99",
                "-no-cnv",
                "--no-display-prompt",
                "--simple-io",
                "--no-escape",
                "--perf",
                "-p",
                engine_prompt,
                "-n",
                str(steps),
                "--temp",
                "0",
                "--top-k",
                "1",
            ]
            if ignore_eos:
                lc_cmd.append("--ignore-eos")
            t1 = time.perf_counter()
            lc_proc = subprocess.run(
                lc_cmd, env=cuda_env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            lc_wall_ms = round((time.perf_counter() - t1) * 1000.0, 1)
            if lc_proc.returncode == 0:
                llama_metrics = parse_llama_timings(lc_proc.stderr)
                lc_text = lc_proc.stdout.strip()
                fr_text = fr_parsed["output_text"].strip()
                shared_len = 0
                for a, b in zip(fr_text, lc_text):
                    if a != b:
                        break
                    shared_len += 1
                res["llama"] = {
                    "wall_ms": lc_wall_ms,
                    "output_text": lc_text,
                    "metrics": llama_metrics,
                }
                res["parity"] = {
                    "comparison_kind": "text",
                    "text_exact_match": bool(fr_text) and fr_text == lc_text,
                    "shared_prefix_chars": shared_len,
                    "fusionrt_chars": len(fr_text),
                    "llama_chars": len(lc_text),
                }
        with self._lock:
            self._last_chat = {
                "context": [
                    Path(model_path).name, sha256(prompt.encode()).hexdigest(),
                    backend, steps, use_graph, use_chatml, ignore_eos,
                ],
                "fusionrt": fr_parsed["metrics"],
                "llama": llama_metrics,
            }
        return res

    def speed_race_sync(self, model_path: str) -> dict[str, Any]:
        if not self.cfg.fusionrt_exe:
            raise RuntimeError("fusionrt executable not found")
        model_path = self._resolve_model(model_path)

        runs: list[dict[str, Any]] = []
        prompt_toks, decode_toks, reps = "128", "64", "3"
        pp, tg = f"pp{prompt_toks}", f"tg{decode_toks}"
        profile = self.cfg.data_dir / "device_profile.json"
        profile_args = ["--profile", str(profile)] if profile.is_file() else []
        cuda_env = cuda_launch_environment(self.cfg.device_index, profile if profile_args else None)
        proc = subprocess.run(
            [
                str(self.cfg.fusionrt_exe), "bench-model", "--model", model_path,
                "--pp", prompt_toks, "--tg", decode_toks, "--reps", reps, "--graph", *profile_args,
            ],
            env=cuda_env,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"fusionrt bench-model failed ({proc.returncode}): {proc.stderr or proc.stdout[-400:]}")
        fused = parse_fusionrt_bench_model_output(proc.stdout)
        if pp not in fused or tg not in fused:
            raise RuntimeError(f"fusionrt bench-model did not report {pp} and {tg}")
        runs.append({
            "engine": "fusionrt CUDA (Fused)",
            "graph": fused["graph"], "pp": int(prompt_toks), "tg": int(decode_toks),
            "reps": fused["reps"], "prompt_kind": "synthetic_tokens",
            "prefill_tok_per_s": round(fused[pp], 1),
            "decode_tok_per_s": round(fused[tg], 1),
            "prefill_ms": None,
            "decode_ms": None,
        })

        if self.cfg.llama_bench_exe:
            lb_proc = subprocess.run(
                [str(self.cfg.llama_bench_exe), "-m", model_path, "-ngl", "99",
                 "-p", prompt_toks, "-n", decode_toks, "-r", reps],
                env=cuda_env,
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            lb = parse_llama_bench_output(lb_proc.stdout) if lb_proc.returncode == 0 else {}
            if pp in lb and tg in lb:
                runs.append({
                    "engine": "llama.cpp CUDA",
                    "graph": None, "pp": int(prompt_toks), "tg": int(decode_toks),
                    "reps": int(reps), "prompt_kind": "synthetic_tokens",
                    "prefill_tok_per_s": round(lb[pp], 1),
                    "decode_tok_per_s": round(lb[tg], 1),
                    "prefill_ms": None,
                    "decode_ms": None,
                })

        race_prompt = (
            "GPU kernel fusion combines sequential memory-bound operations into a single kernel launch. " * 12
        ).strip()
        configs = [
            ("fusionrt CUDA (Unfused Eager)", ["--backend", "cuda", "--unfused", "--no-graph", *profile_args]),
            ("fusionrt Vulkan:0 (Batched)", ["--backend", "vulkan", "--vk-device", "0"]),
        ]
        for label, extra in configs:
            cmd = [
                str(self.cfg.fusionrt_exe),
                "run",
                *extra,
                "--model",
                model_path,
                "--prompt",
                race_prompt,
                "--steps",
                decode_toks,
                "--ignore-eos",
            ]
            proc = subprocess.run(
                cmd, env=cuda_env if extra[1] == "cuda" else None, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=180,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if proc.returncode != 0:
                continue
            parsed = parse_fusionrt_run_output(proc.stdout)
            m = parsed["metrics"]
            runs.append(
                {
                    "engine": label,
                    "reference": True,
                    "pp": m.get("prompt_toks"), "tg": m.get("gen_toks"),
                    "reps": 1, "prompt_kind": "natural_text",
                    "graph": {"true": True, "false": False}.get(m.get("graph")),
                    "prefill_tok_per_s": round(float(m.get("prefill_tok/s", 0.0)), 1),
                    "decode_tok_per_s": round(float(m.get("decode_tok/s", 0.0)), 1),
                    "prefill_ms": round(float(m.get("prefill_ms", 0.0)), 2),
                    "decode_ms": round(float(m.get("decode_ms", 0.0)), 2),
                }
            )

        result = {
            "generated_at": utc_now_iso(), "model": Path(model_path).name,
            "prompt_toks": int(prompt_toks), "decode_toks": int(decode_toks), "reps": int(reps), "runs": runs,
        }
        with self._lock:
            self._last_race = result
        return result


class _RequestError(ValueError):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class _RequestReader(io.RawIOBase):
    """Apply one receive budget even when buffered reads need many socket reads."""

    def __init__(self, connection: socket.socket, deadline: float) -> None:
        self.connection = connection
        self.deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Request deadline exceeded")
        self.connection.settimeout(remaining)
        return self.connection.recv_into(buffer)


def make_handler(
    state: UiState, allowed_hosts: set[str], auth_token: str | None, scheme: str, request_timeout: float,
) -> type[BaseHTTPRequestHandler]:
    bearer = auth_token.encode("ascii") if auth_token is not None else None
    basic = base64.b64encode(b"kernprobe:" + bearer) if bearer is not None else None
    default_port = 443 if scheme == "https" else 80

    class Handler(BaseHTTPRequestHandler):
        def __init__(self, request, client_address, server, deadline: float) -> None:
            self.deadline = deadline
            super().__init__(request, client_address, server)

        def setup(self) -> None:
            super().setup()
            self.rfile.close()
            self.rfile = io.BufferedReader(_RequestReader(self.connection, self.deadline))

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == HTTPStatus.UNAUTHORIZED:
                self.send_header("WWW-Authenticate", 'Basic realm="kernprobe"')
                self.send_header("WWW-Authenticate", "Bearer")
            self.end_headers()
            self.wfile.write(body)

        def _check_request(self, *, write: bool = False) -> None:
            hosts = self.headers.get_all("Host", [])
            port = self.server.server_port
            authorities = {f"{host}:{port}" for host in allowed_hosts}
            if port == default_port:
                authorities.update(allowed_hosts)
            if len(hosts) != 1 or hosts[0].lower() not in authorities:
                raise _RequestError(HTTPStatus.FORBIDDEN, "Host is not allowed")
            origins = self.headers.get_all("Origin", [])
            authority = hosts[0].lower()
            expected_origins = {f"{scheme}://{authority}"}
            if port == default_port:
                hostname = authority.removesuffix(f":{default_port}")
                expected_origins.update({f"{scheme}://{hostname}", f"{scheme}://{hostname}:{default_port}"})
            if origins and (len(origins) != 1 or origins[0].lower() not in expected_origins):
                raise _RequestError(HTTPStatus.FORBIDDEN, "Origin does not match the WebUI")
            if bearer is not None:
                auth = self.headers.get_all("Authorization", [])
                kind, _, token = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
                expected = {"bearer": bearer, "basic": basic}.get(kind.lower())
                if expected is None or not secrets.compare_digest(token.encode(), expected):
                    raise _RequestError(HTTPStatus.UNAUTHORIZED, "WebUI authentication is required")
            if write:
                tokens = self.headers.get_all("X-Kernprobe-Token", [])
                if len(tokens) != 1 or not secrets.compare_digest(tokens[0].encode(), state.request_token.encode()):
                    raise _RequestError(HTTPStatus.FORBIDDEN, "Valid WebUI request token is required")

        def _finish_read(self) -> None:
            self.connection.settimeout(request_timeout)
            if time.monotonic() >= self.deadline:
                raise _RequestError(HTTPStatus.REQUEST_TIMEOUT, "Request deadline exceeded")

        def _read_json_body(self) -> dict[str, Any]:
            if len(self.headers.get_all("Content-Type", [])) != 1 or (
                self.headers.get_content_type() != "application/json"
            ):
                raise _RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Use Content-Type: application/json")
            lengths = self.headers.get_all("Content-Length", [])
            if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
                raise _RequestError(HTTPStatus.BAD_REQUEST, "A single valid Content-Length is required")
            size = lengths[0].lstrip("0") or "0"
            if len(size) > len(str(_MAX_REQUEST_BYTES)) or int(size) > _MAX_REQUEST_BYTES:
                raise _RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large")
            length = int(size)
            try:
                raw = self.rfile.read(length)
            except TimeoutError as exc:
                self.connection.settimeout(request_timeout)
                raise _RequestError(HTTPStatus.REQUEST_TIMEOUT, "Request body timed out") from exc
            self._finish_read()
            if len(raw) != length:
                raise _RequestError(HTTPStatus.BAD_REQUEST, "Incomplete request body")
            body = loads_strict_json(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            return body

        def do_GET(self) -> None:
            try:
                self._finish_read()
                self._check_request()
            except _RequestError as exc:
                self._send_json(exc.status, {"error": str(exc)})
                return
            url = urlparse(self.path)
            path = url.path
            if path in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                nonce = secrets.token_urlsafe(18)
                body = html_path.read_bytes().replace(_TOKEN_PLACEHOLDER, state.request_token.encode("ascii"))
                body = body.replace(_NONCE_PLACEHOLDER, nonce.encode("ascii"))
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header(
                    "Content-Security-Policy",
                    f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; "
                    "img-src data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
                )
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/raw/inferpeak.html":
                raw_html = state.cfg.data_dir / "inferpeak.html"
                if not raw_html.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "inferpeak.html not generated yet")
                    return
                body = raw_html.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Security-Policy", "sandbox allow-scripts")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                self._send_json(HTTPStatus.OK, state.snapshot_state())
                return

            if path in ("/api/profile", "/api/history", "/api/history/diff", "/api/roofline"):
                try:
                    if path == "/api/profile":
                        payload = read_json_object(state.cfg.data_dir / "device_profile.json")
                    elif path == "/api/history":
                        payload = {"snapshots": state.list_snapshots()}
                    elif path == "/api/history/diff":
                        query = parse_qs(url.query)
                        payload = state.diff_history(query.get("base", [""])[0], query.get("target", [""])[0])
                    else:
                        payload = state.roofline()
                    self._send_json(HTTPStatus.OK, payload)
                except FileNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Required data is missing"})
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path.startswith("/api/job/"):
                job_id = path[len("/api/job/") :]
                job = state.get_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                else:
                    self._send_json(HTTPStatus.OK, job)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            try:
                self._check_request(write=True)
                path = urlparse(self.path).path
                body = self._read_json_body()
                if path == "/api/history/save":
                    snapshot = state.save_snapshot(body.get("label", ""))
                    self._send_json(HTTPStatus.CREATED, snapshot)
                    return

                if path == "/api/run-suite":
                    quick = bool(body.get("quick", True))
                    include_st = bool(body.get("include_selftest", True))
                    job_id = state.start_job("suite", lambda: state.run_suite_sync(quick=quick, include_selftest=include_st))
                    self._send_json(HTTPStatus.ACCEPTED, {"job_id": job_id})
                    return

                if path == "/api/run-selftest":
                    job_id = state.start_job("selftest", state.run_selftest_sync)
                    self._send_json(HTTPStatus.ACCEPTED, {"job_id": job_id})
                    return

                if path == "/api/chat-compare":
                    res = state.chat_compare(body)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/speed-race":
                    model_path = state._resolve_model(body.get("model_path"))
                    job_id = state.start_job("speed_race", lambda: state.speed_race_sync(model_path))
                    self._send_json(HTTPStatus.ACCEPTED, {"job_id": job_id})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
            except _RequestError as exc:
                self._send_json(exc.status, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def _host_literal(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def create_server(
    cfg: UiConfig, host: str = "127.0.0.1", port: int = 8765, *, auth_token: str | None = None,
    tls_cert: str | Path | None = None, tls_key: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, UiState]:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    loopback = address.is_loopback if address is not None else host.lower() == "localhost"
    if not loopback:
        auth_token = auth_token if auth_token is not None else os.environ.get("KERNPROBE_UI_AUTH_TOKEN")
        if not auth_token:
            raise ValueError("Non-loopback WebUI binds require a bearer token in KERNPROBE_UI_AUTH_TOKEN")
    if auth_token is not None and not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", auth_token):
        raise ValueError("Invalid WebUI authentication token")
    if bool(tls_cert) != bool(tls_key) or (not loopback or auth_token is not None) and not tls_cert:
        raise ValueError("Authenticated and non-loopback WebUI binds require both --tls-cert and --tls-key")
    tls = None
    if tls_cert and tls_key:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(tls_cert, tls_key, password=lambda: "")
    allowed_hosts = {_host_literal(host.lower())}
    if host.lower() in {"", "localhost", "127.0.0.1", "0.0.0.0", "::"}:
        allowed_hosts.update({"localhost", "127.0.0.1"})
    if host == "::":
        allowed_hosts.add("[::1]")
    if public_host := os.environ.get("KERNPROBE_UI_ALLOWED_HOST"):
        allowed_hosts.add(_host_literal(public_host.lower()))

    request_timeout = _REQUEST_TIMEOUT_S
    slots = threading.BoundedSemaphore(_MAX_HTTP_HANDLERS)

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if address is not None and address.version == 6 else socket.AF_INET

        def process_request(self, request, client_address) -> None:
            if not slots.acquire(blocking=False):
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                slots.release()
                raise

        def process_request_thread(self, request, client_address) -> None:
            deadline = time.monotonic() + request_timeout
            try:
                request.settimeout(request_timeout)
                if tls is not None:
                    try:
                        request = tls.wrap_socket(request, server_side=True)
                    except OSError:
                        return
                self.RequestHandlerClass(request, client_address, self, deadline)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception:
                self.handle_error(request, client_address)
            finally:
                try:
                    self.shutdown_request(request)
                finally:
                    slots.release()

    state = UiState(cfg)
    bind_host = "127.0.0.1" if host.lower() == "localhost" else host
    handler = make_handler(state, allowed_hosts, auth_token, "https" if tls else "http", request_timeout)
    server = Server((bind_host, port), handler)
    return server, state


def run_webui(
    cfg: UiConfig,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    *,
    tls_cert: str | None = None,
    tls_key: str | None = None,
) -> int:
    server, _ = create_server(cfg, host=host, port=port, tls_cert=tls_cert, tls_key=tls_key)
    actual_port = server.server_address[1]
    url = f"{'https' if tls_cert else 'http'}://{_host_literal(host)}:{actual_port}/"
    print(f"kernprobe WebUI running at {url}")
    print(f"Data directory: {cfg.data_dir}")
    print("Press Ctrl+C to stop.")
    if open_browser and ipaddress.ip_address(server.server_address[0]).is_loopback:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WebUI.")
    finally:
        server.server_close()
    return 0
