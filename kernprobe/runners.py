"""Kernel runners for PyTorch/Triton callables, C++/CUDA DLLs, and external Vulkan/C++ CLIs."""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from kernprobe.timing import parse_vulkan_timestamp_output


def load_callable(spec: str) -> Callable[..., Any]:
    """Load a callable from 'pkg.mod:attr' or 'path/to/file.py:attr'."""
    if ":" not in spec:
        raise ValueError(f"Callable spec must be 'module_or_path:func', got {spec!r}")
    mod_part, attr_part = spec.rsplit(":", 1)

    if mod_part.endswith(".py") or os.path.sep in mod_part or "/" in mod_part:
        file_path = Path(mod_part).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Python module file not found: {file_path}")
        module_name = f"_kernprobe_dyn_{file_path.stem}"
        loader_spec = importlib.util.spec_from_file_location(module_name, file_path)
        if loader_spec is None or loader_spec.loader is None:
            raise ImportError(f"Cannot load module from {file_path}")
        module = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)

    fn = getattr(module, attr_part)
    if not callable(fn):
        raise TypeError(f"{spec!r} resolved to non-callable {type(fn).__name__}")
    return fn


def find_vcvars64() -> str | None:
    """Locate MSVC vcvars64.bat on Windows without hardcoded user/drive paths."""
    if os.name != "nt":
        return None
    env_override = os.environ.get("KERNPROBE_VCVARS64")
    if env_override and Path(env_override).exists():
        return env_override

    for env_var in ("VCINSTALLDIR", "VSINSTALLDIR"):
        base = os.environ.get(env_var)
        if base:
            cand = Path(base) / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.exists():
                return str(cand)
            cand2 = Path(base) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand2.exists():
                return str(cand2)

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ).strip()
            if out:
                cand = Path(out.splitlines()[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return str(cand)
        except Exception:
            pass

    # Fallback: scan standard Program Files VS editions
    for pf in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")):
        if not pf:
            continue
        vs_root = Path(pf) / "Microsoft Visual Studio"
        if vs_root.exists():
            for match in vs_root.glob("**/VC/Auxiliary/Build/vcvars64.bat"):
                return str(match)
    return None


def compile_cuda_dll(
    cu_source: Path | str,
    output_dll: Path | str,
    arch: str = "sm_120",
    extra_flags: Sequence[str] = (),
) -> Path:
    """Compile a CUDA .cu file into a shared library (.dll on Windows, .so on POSIX)."""
    src = Path(cu_source).resolve()
    out = Path(output_dll).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise FileNotFoundError("nvcc not found on PATH")

    if os.name == "nt":
        vcvars = find_vcvars64()
        if not vcvars:
            raise FileNotFoundError("Could not locate vcvars64.bat for MSVC + nvcc build")
        flags_str = " ".join(extra_flags)
        with tempfile.TemporaryDirectory(prefix="kernprobe_nvcc_") as tmpdir:
            bat = Path(tmpdir) / "build_cuda.cmd"
            bat.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul || exit /b 1\r\n'
                f'"{nvcc}" -shared -O3 -arch={arch} {flags_str} "{src}" -o "{out}"\r\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["cmd", "/d", "/c", str(bat)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
    else:
        cmd = [nvcc, "-shared", "-Xcompiler", "-fPIC", "-O3", f"-arch={arch}", *extra_flags, str(src), "-o", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    if proc.returncode != 0:
        raise RuntimeError(f"nvcc compile failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return out


def compile_vulkan_probe(
    cpp_source: Path | str,
    comp_source: Path | str,
    output_exe: Path | str,
) -> Path:
    """Compile a Vulkan C++ CLI + GLSL compute shader into an executable + .spv sidecar."""
    cpp = Path(cpp_source).resolve()
    comp = Path(comp_source).resolve()
    out = Path(output_exe).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    spv_out = out.with_suffix(".spv")

    glslc = shutil.which("glslc")
    if not glslc:
        raise FileNotFoundError("glslc not found on PATH")
    vk_sdk = os.environ.get("VULKAN_SDK")
    if not vk_sdk:
        raise FileNotFoundError("VULKAN_SDK environment variable is not set")

    shader_proc = subprocess.run(
        [glslc, str(comp), "-o", str(spv_out)], capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if shader_proc.returncode != 0:
        raise RuntimeError(f"glslc failed:\n{shader_proc.stdout}\n{shader_proc.stderr}")

    if os.name == "nt":
        vcvars = find_vcvars64()
        if not vcvars:
            raise FileNotFoundError("Could not locate vcvars64.bat for MSVC build")
        inc = Path(vk_sdk) / "Include"
        lib = Path(vk_sdk) / "Lib" / "vulkan-1.lib"
        with tempfile.TemporaryDirectory(prefix="kernprobe_vk_") as tmpdir:
            bat = Path(tmpdir) / "build_vulkan.cmd"
            bat.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul || exit /b 1\r\n'
                f'cl /nologo /std:c++20 /O2 /EHsc /I"{inc}" "{cpp}" /Fe:"{out}" /link "{lib}"\r\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["cmd", "/d", "/c", str(bat)],
                cwd=str(out.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
    else:
        cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
        proc = subprocess.run(
            [cxx, "-std=c++20", "-O2", str(cpp), "-lvulkan", "-o", str(out)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    if proc.returncode != 0:
        raise RuntimeError(f"Vulkan C++ build failed:\n{proc.stdout}\n{proc.stderr}")
    return out


class CudaDllRunner:
    """Loads a C++/CUDA shared library and invokes exported kernel functions on torch CUDA tensors."""

    def __init__(self, dll_path: Path | str) -> None:
        self.dll_path = Path(dll_path).resolve()
        if not self.dll_path.exists():
            raise FileNotFoundError(f"CUDA DLL not found: {self.dll_path}")
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(self.dll_path.parent))
        self.lib = ctypes.CDLL(str(self.dll_path))

    def get_fn(
        self,
        symbol: str,
        argtypes: Sequence[Any] | None = None,
        restype: Any = ctypes.c_int,
    ) -> Any:
        fn = getattr(self.lib, symbol)
        if argtypes is not None:
            fn.argtypes = list(argtypes)
        fn.restype = restype
        return fn

    def call_tensor_kernel(
        self,
        symbol: str,
        args: Sequence[Any],
        argtypes: Sequence[Any] | None = None,
    ) -> int:
        """Call a DLL export, converting torch.Tensor arguments to void* data_ptr()."""
        c_args = []
        inferred_types = []
        for item in args:
            if isinstance(item, torch.Tensor):
                c_args.append(ctypes.c_void_p(item.data_ptr()))
                inferred_types.append(ctypes.c_void_p)
            elif isinstance(item, bool):
                c_args.append(ctypes.c_int(int(item)))
                inferred_types.append(ctypes.c_int)
            elif isinstance(item, int):
                c_args.append(ctypes.c_int64(item))
                inferred_types.append(ctypes.c_int64)
            elif isinstance(item, float):
                c_args.append(ctypes.c_double(item))
                inferred_types.append(ctypes.c_double)
            else:
                c_args.append(item)
                inferred_types.append(type(item))

        fn = self.get_fn(symbol, argtypes=argtypes or inferred_types, restype=ctypes.c_int)
        rc = int(fn(*c_args))
        if rc != 0:
            raise RuntimeError(f"CUDA DLL symbol {symbol!r} returned non-zero status {rc}")
        return rc


class ExternalCliRunner:
    """Runs an external Vulkan/C++ CLI binary with tensor exchange and Vulkan timestamp parsing."""

    def __init__(self, executable: Path | str, base_args: Sequence[str] = ()) -> None:
        self.executable = str(executable)
        self.base_args = list(base_args)

    def run(
        self,
        inputs: Sequence[torch.Tensor] = (),
        extra_args: Sequence[str] = (),
        iters: int = 20,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        """Execute external runner using temp .npy input/output files and parse JSON + timestamps."""
        with tempfile.TemporaryDirectory(prefix="kernprobe_cli_") as tmpdir:
            tmp = Path(tmpdir)
            input_paths: list[str] = []
            for idx, t in enumerate(inputs):
                p = tmp / f"in_{idx}.npy"
                arr = t.detach().cpu().numpy()
                np.save(p, arr)
                input_paths.append(str(p))

            out_npy = tmp / "out.npy"
            out_json = tmp / "report.json"

            cmd = [self.executable, *self.base_args, *extra_args]
            if input_paths:
                cmd.extend(["--input", input_paths[0]])
            cmd.extend(["--output", str(out_npy), "--json", str(out_json), "--iters", str(iters)])

            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"External CLI runner failed ({proc.returncode}): {' '.join(cmd)}\n"
                    f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
                )

            meta: dict[str, Any] = {}
            if out_json.exists():
                raw_json = out_json.read_text(encoding="utf-8")
                meta = json.loads(raw_json)
                timing_stats = parse_vulkan_timestamp_output(raw_json)
            else:
                timing_stats = parse_vulkan_timestamp_output(proc.stdout)

            output_tensor: torch.Tensor | None = None
            if out_npy.exists():
                output_tensor = torch.from_numpy(np.load(out_npy))

            return {
                "timing": timing_stats,
                "output": output_tensor,
                "meta": meta,
                "stdout": proc.stdout,
            }
