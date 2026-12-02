"""Shared companion-tool steps for the CLI and WebUI suites."""

import json
import math
import os
import subprocess
from pathlib import Path

import torch

from kernprobe.device import artifact_device_uuid, normalize_device_uuid
from kernprobe.model_files import is_gguf_projector
from kernprobe.schema import finite_number, has_valid_timing, read_json_object, validate_report
from kernprobe.selftest.suite import run_fault_injection_suite


def run_suite_benchmark(
    command: list[str], report_path: Path, *, env: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    try:
        proc = subprocess.run(
            command, check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240, env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 0, [str(exc)]

    errors = [f"Exit code {proc.returncode}"] if proc.returncode else []
    if proc.returncode and (proc.stderr or proc.stdout):
        errors.append((proc.stderr or proc.stdout).strip()[-400:])
    try:
        report = read_json_object(report_path)
    except (OSError, ValueError) as exc:
        return 0, errors + [str(exc)]
    schema_errors = validate_report(report)
    if schema_errors:
        return 0, errors + schema_errors

    def group(entry: dict) -> tuple:
        return entry["backend"], entry.get("device_index", 0), entry["suite"]

    valid = [entry for entry in report["benchmarks"] if entry["status"] == "pass" and has_valid_timing(entry)]
    measured_groups = {group(entry) for entry in valid}
    for entry in report["benchmarks"]:
        if entry["status"] == "pass" and has_valid_timing(entry):
            continue
        if entry["status"] == "skip" and entry.get("expected_skip") is True and entry.get("notes"):
            if entry.get("skip_reason") != "memory_budget" or group(entry) in measured_groups:
                continue
            errors.append(f"{entry['id']}: no measurements for the memory-capped probe group")
            continue
        detail = entry.get("notes") or ("invalid timing" if entry["status"] == "pass" else entry["status"])
        errors.append(f"{entry['id']}: {detail}")
    if not valid:
        errors.append("No valid benchmark cases ran")
    summary = report.get("summary", {})
    if summary.get("overall_status") == "fail" or summary.get("failed", 0) > 0:
        errors.append("Benchmark report marked the run as failed")
    return len(valid), errors


def prepare_suite_outputs(out_dir: Path, *, inferpeak: bool, fusionrt: bool) -> None:
    # Clear superseded results so a skipped or failed stage cannot serve a previous run's data.
    if inferpeak:
        (out_dir / "inferpeak.json").unlink(missing_ok=True)
        (out_dir / "device_profile.json").unlink(missing_ok=True)
    if fusionrt:
        (out_dir / "fusionrt_bench.json").unlink(missing_ok=True)
    if inferpeak or fusionrt:
        (out_dir / "fusionrt_ops_trace.json").unlink(missing_ok=True)


def inferpeak_suite_command(exe: Path, out_dir: Path, quick: bool, device_index: int | None = None) -> list[str]:
    cmd = [
        str(exe), "--backend", "all", "--suite", "all",
        "--json", str(out_dir / "inferpeak.json"),
        "--md", str(out_dir / "inferpeak.md"),
        "--html", str(out_dir / "inferpeak.html"),
        "--export-profile", str(out_dir / "device_profile.json"),
    ]
    if quick:
        cmd.append("--quick")
    if device_index is not None:
        cmd.extend(["--device", str(device_index)])
    return cmd


def _cuda_device_identity(index: int) -> dict:
    if type(index) is not int or index < 0 or not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    props = torch.cuda.get_device_properties(index)
    device_uuid = normalize_device_uuid(getattr(props, "uuid", None))
    if not device_uuid:
        raise ValueError(f"CUDA device {index} did not report a UUID")
    return {"device_index": index, "device_uuid": device_uuid, "device_name": props.name, "backend": "cuda"}


def _cuda_environment(device: dict) -> dict[str, str]:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=f"GPU-{device['device_uuid']}")


def _check_profile_device(profile: dict, device: dict) -> None:
    if (profile.get("schema_version") != "device_profile.v1" or profile.get("backend") != "cuda"
            or artifact_device_uuid(profile) != device["device_uuid"]):
        raise ValueError(f"Device profile identity does not match CUDA device {device['device_index']}")


def _profile_cuda_device(profile: dict, index: int | None) -> dict:
    if index is not None:
        device = _cuda_device_identity(index)
        _check_profile_device(profile, device)
        return device
    uuid = artifact_device_uuid(profile)
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        if uuid and normalize_device_uuid(getattr(props, "uuid", None)) == uuid:
            device = _cuda_device_identity(index)
            _check_profile_device(profile, device)
            return device
    raise ValueError("Device profile CUDA UUID is unavailable in the current process")


def _profile_measurements_match(profile: dict, applied: dict) -> bool:
    if profile.get("generated_at") is not None and applied.get("generated_at") != profile["generated_at"]:
        return False
    for key in ("measured_hbm_bw_gbps", "pcie_h2d_gbps"):
        if profile.get(key) is None:
            continue
        expected, observed = finite_number(profile[key]), finite_number(applied.get(key))
        # Older FusionRT trace writers stored nine significant digits.
        if expected is None or observed is None or not math.isclose(expected, observed, rel_tol=5e-9, abs_tol=0.0):
            return False
    return True


def cuda_launch_environment(device_index: int | None, profile_path: Path | None = None) -> dict[str, str] | None:
    profile = read_json_object(profile_path) if profile_path is not None else None
    if profile is not None and (device_index is not None or artifact_device_uuid(profile)):
        return _cuda_environment(_profile_cuda_device(profile, device_index))
    return _cuda_environment(_cuda_device_identity(device_index)) if device_index is not None else None


def run_suite_ops_trace(exe: Path, out_dir: Path, device_index: int | None = None) -> Path | None:
    models = sorted(p for p in out_dir.rglob("*.gguf") if p.is_file() and not is_gguf_projector(p))
    model = max(models, key=lambda p: p.stat().st_size, default=None)
    if model is None:
        return None

    profile_path = out_dir / "device_profile.json"
    profile = read_json_object(profile_path)
    device = _profile_cuda_device(profile, device_index)
    trace = out_dir / "fusionrt_ops_trace.json"
    try:
        proc = subprocess.run(
            [
                str(exe), "run", "--backend", "cuda", "--model", str(model),
                "--profile", str(profile_path),
                "--profile-ops", str(trace), "--prompt", "Explain CUDA warp shuffle briefly.",
                "--steps", "24", "--ignore-eos",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            env=_cuda_environment(device),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"fusionrt run failed ({proc.returncode}): {proc.stderr or proc.stdout[-400:]}")
        result = read_json_object(trace)
        if not isinstance(result.get("ops"), list) or not result["ops"] or not all(isinstance(op, dict) for op in result["ops"]):
            raise ValueError("fusionrt did not produce operator timings")
        # fusionrt uses ordinal 0 in the child. The UUID mask makes that the only visible GPU.
        if (type(result.get("device_index")) is not int or result["device_index"] != 0
                or artifact_device_uuid(result) != device["device_uuid"]):
            raise ValueError("fusionrt trace has conflicting CUDA device identity")
        if result.get("backend") != "cuda" or any(op.get("backend") not in (None, "cuda") for op in result["ops"]):
            raise ValueError("fusionrt trace has conflicting CUDA backend")
        applied = result.get("applied_device_profile")
        if (not isinstance(applied, dict) or applied.get("loaded_from_file") is not True
                or applied.get("backend") != "cuda" or artifact_device_uuid(applied) != device["device_uuid"]
                or not _profile_measurements_match(profile, applied)):
            raise ValueError("fusionrt trace does not confirm the requested CUDA device profile was applied")
        result["applied_device_profile_verified"] = True
        result.pop("uuid", None)
        trace.write_text(
            json.dumps(result | device, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        trace.unlink(missing_ok=True)
        raise
    return trace


def run_suite_stages(
    out_dir: Path, inferpeak: Path | None, fusionrt: Path | None, *, quick: bool,
    include_selftest: bool, include_triton: bool = True, include_vulkan: bool = True,
    device_index: int | None = None,
) -> tuple[dict, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_suite_outputs(out_dir, inferpeak=inferpeak is not None, fusionrt=fusionrt is not None)
    result = {"valid_cases": 0}
    errors = []
    try:
        device = _cuda_device_identity(device_index) if device_index is not None else None
    except ValueError as exc:
        return result, [str(exc)]
    if device:
        result["device"] = device

    if include_selftest:
        try:
            if device:
                with torch.cuda.device(device_index):
                    st = run_fault_injection_suite(include_triton=include_triton, include_vulkan=include_vulkan)
            else:
                st = run_fault_injection_suite(include_triton=include_triton, include_vulkan=include_vulkan)
            result["selftest"] = st
            cases = st["results"]
            failed = [case for case in cases if case["passed"] is not True or case.get("status", "pass") != "pass"]
            result["valid_cases"] += len(cases) - len(failed)
            if not cases or st["total"] != len(cases):
                errors.append("kernprobe selftest returned no cases or an incomplete result list")
            if not st["all_passed"] or failed:
                errors.append("kernprobe selftest had failed or skipped cases")
                errors.extend(f"{case['id']}: {case.get('details', '')}" for case in failed)
        except (OSError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
            errors.append(f"kernprobe selftest: {exc}")

    profile_ready = False
    if inferpeak is not None:
        count, issues = run_suite_benchmark(
            inferpeak_suite_command(inferpeak, out_dir, quick, device_index), out_dir / "inferpeak.json",
        )
        result["inferpeak_cases"] = count
        result["valid_cases"] += count
        profile_path = out_dir / "device_profile.json"
        if not issues:
            try:
                profile = read_json_object(profile_path)
                if device:
                    _check_profile_device(profile, device)
                elif profile.get("schema_version") != "device_profile.v1":
                    raise ValueError("Expected device_profile.v1")
            except (OSError, ValueError) as exc:
                issues.append(str(exc))
        profile_ready = not issues
        result["profile_ready"] = profile_ready
        if not profile_ready:
            profile_path.unlink(missing_ok=True)
        errors.extend(f"inferpeak: {issue}" for issue in issues)

    if fusionrt is not None:
        report_path = out_dir / "fusionrt_bench.json"
        count, issues = run_suite_benchmark(
            [str(fusionrt), "bench", "--suite", "all", "--output", str(report_path)], report_path,
            env=_cuda_environment(device) if device else None,
        )
        result["fusionrt_cases"] = count
        result["valid_cases"] += count
        errors.extend(f"fusionrt bench: {issue}" for issue in issues)
        if not issues and profile_ready:
            try:
                trace = run_suite_ops_trace(fusionrt, out_dir, device_index)
                result["ops_trace"] = trace.name if trace else None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                errors.append(f"fusionrt run: {exc}")

    if not result["valid_cases"]:
        errors.append("No valid cases ran in the suite")
    return result, errors
