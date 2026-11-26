"""Shared companion-tool steps for the CLI and WebUI suites."""

import subprocess
from pathlib import Path


def prepare_suite_outputs(out_dir: Path, *, inferpeak: bool, fusionrt: bool) -> None:
    # Clear superseded results so a skipped or failed stage cannot serve a previous run's data.
    if inferpeak:
        (out_dir / "inferpeak.json").unlink(missing_ok=True)
        (out_dir / "device_profile.json").unlink(missing_ok=True)
    if fusionrt:
        (out_dir / "fusionrt_bench.json").unlink(missing_ok=True)
    if inferpeak or fusionrt:
        (out_dir / "fusionrt_ops_trace.json").unlink(missing_ok=True)


def inferpeak_suite_command(exe: Path, out_dir: Path, quick: bool) -> list[str]:
    cmd = [
        str(exe), "--backend", "all", "--suite", "all",
        "--json", str(out_dir / "inferpeak.json"),
        "--md", str(out_dir / "inferpeak.md"),
        "--html", str(out_dir / "inferpeak.html"),
        "--export-profile", str(out_dir / "device_profile.json"),
    ]
    if quick:
        cmd.append("--quick")
    return cmd


def run_suite_ops_trace(exe: Path, out_dir: Path) -> Path | None:
    models = sorted(p for p in out_dir.rglob("*.gguf") if p.is_file())
    model = max(models, key=lambda p: p.stat().st_size, default=None)
    if model is None:
        return None

    trace = out_dir / "fusionrt_ops_trace.json"
    try:
        proc = subprocess.run(
            [
                str(exe), "run", "--model", str(model),
                "--profile", str(out_dir / "device_profile.json"),
                "--profile-ops", str(trace), "--prompt", "Explain CUDA warp shuffle briefly.",
                "--steps", "24", "--ignore-eos",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"fusionrt run failed ({proc.returncode}): {proc.stderr or proc.stdout[-400:]}")
        if not trace.is_file():
            raise RuntimeError(f"fusionrt did not write {trace.name}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        trace.unlink(missing_ok=True)
        raise
    return trace
