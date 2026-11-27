"""Hardware discovery and NVML GPU telemetry sampling."""

from __future__ import annotations

import ctypes
import os
import platform
import time
from dataclasses import dataclass
from typing import Any

import torch

from kernprobe.device import normalize_device_uuid


@dataclass
class ClockTempSample:
    timestamp_ms: float
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    pstate: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_ms": round(self.timestamp_ms, 3),
            "sm_clock_mhz": self.sm_clock_mhz,
            "mem_clock_mhz": self.mem_clock_mhz,
            "temp_c": self.temp_c,
            "power_w": self.power_w,
            "pstate": self.pstate,
        }


class NvmlSampler:
    """Lightweight ctypes wrapper around NVIDIA Management Library (nvml.dll / libnvidia-ml.so.1)."""

    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_TEMPERATURE_GPU = 0

    def __init__(self, device_index: int | None = 0) -> None:
        self.device_index = device_index
        self._lib: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self.available = False
        self.driver_version: str | None = None
        self.gpu_name: str | None = None
        if device_index is not None:
            self._init_nvml(device_index)

    def _load_library(self) -> ctypes.CDLL | None:
        if os.name == "nt":
            candidates = [
                "nvml.dll",
                os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
                os.path.join(
                    os.environ.get("ProgramFiles", r"C:\Program Files"),
                    "NVIDIA Corporation",
                    "NVSMI",
                    "nvml.dll",
                ),
            ]
            for cand in candidates:
                try:
                    return ctypes.WinDLL(cand)
                except OSError:
                    continue
        else:
            for cand in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
                try:
                    return ctypes.CDLL(cand)
                except OSError:
                    continue
        return None

    def _init_nvml(self, device_index: int) -> None:
        lib = self._load_library()
        if lib is None:
            return
        try:
            if lib.nvmlInit_v2() != 0:
                return
            self._lib = lib
            drv_buf = ctypes.create_string_buffer(96)
            if lib.nvmlSystemGetDriverVersion(drv_buf, 96) == 0:
                self.driver_version = drv_buf.value.decode("utf-8", errors="replace")

            handle = ctypes.c_void_p()
            rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(handle))
            if rc != 0:
                return
            self._handle = handle
            name_buf = ctypes.create_string_buffer(128)
            if lib.nvmlDeviceGetName(self._handle, name_buf, 128) == 0:
                self.gpu_name = name_buf.value.decode("utf-8", errors="replace")
            self.available = True
        except Exception:
            self.available = False

    def sample(self, t0_perf: float | None = None) -> ClockTempSample:
        ts_ms = (time.perf_counter() - t0_perf) * 1000.0 if t0_perf is not None else 0.0
        if not self.available or self._lib is None:
            return ClockTempSample(timestamp_ms=ts_ms)

        lib = self._lib
        sm_clk = ctypes.c_uint()
        mem_clk = ctypes.c_uint()
        temp = ctypes.c_uint()
        power_mw = ctypes.c_uint()
        pstate = ctypes.c_int()

        sm_val = float(sm_clk.value) if lib.nvmlDeviceGetClockInfo(self._handle, self.NVML_CLOCK_SM, ctypes.byref(sm_clk)) == 0 else None
        mem_val = float(mem_clk.value) if lib.nvmlDeviceGetClockInfo(self._handle, self.NVML_CLOCK_MEM, ctypes.byref(mem_clk)) == 0 else None
        temp_val = float(temp.value) if lib.nvmlDeviceGetTemperature(self._handle, self.NVML_TEMPERATURE_GPU, ctypes.byref(temp)) == 0 else None
        power_val = round(power_mw.value / 1000.0, 2) if lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw)) == 0 else None
        pstate_val = f"P{pstate.value}" if lib.nvmlDeviceGetPerformanceState(self._handle, ctypes.byref(pstate)) == 0 else None

        return ClockTempSample(
            timestamp_ms=ts_ms,
            sm_clock_mhz=sm_val,
            mem_clock_mhz=mem_val,
            temp_c=temp_val,
            power_w=power_val,
            pstate=pstate_val,
        )

    def throttle_reasons(self) -> list[str]:
        if not self.available or self._lib is None:
            return []
        bits = ctypes.c_ulonglong()
        if self._lib.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle, ctypes.byref(bits)) != 0:
            return []
        flags = bits.value
        mapping = [
            (0x0000000000000001, "gpu_idle"),
            (0x0000000000000002, "applications_clocks_setting"),
            (0x0000000000000004, "sw_power_cap"),
            (0x0000000000000008, "hw_slowdown"),
            (0x0000000000000010, "sync_boost"),
            (0x0000000000000020, "sw_thermal_slowdown"),
            (0x0000000000000040, "hw_thermal_slowdown"),
            (0x0000000000000080, "hw_power_brake_slowdown"),
            (0x0000000000000100, "display_clock_setting"),
        ]
        reasons = [name for mask, name in mapping if flags & mask]
        return reasons

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None
            self.available = False


def get_device_l2_bytes(device_index: int = 0) -> int:
    """Return L2 cache size in bytes for the selected CUDA device, or 0 if unavailable."""
    if not torch.cuda.is_available():
        return 0
    props = torch.cuda.get_device_properties(device_index)
    return int(getattr(props, "L2_cache_size", 0))


def collect_hardware_info(device_index: int | None = 0) -> dict[str, Any]:
    """Collect host, CUDA/CPU device, and NVML telemetry metadata matching bench_report.v1."""
    host: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine() or "x86_64",
        "cpu_model": platform.processor() or "unknown",
        "cpu_cores": os.cpu_count() or 1,
    }

    devices: list[dict[str, Any]] = []
    nvml = NvmlSampler(device_index=device_index)
    try:
        if device_index is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_index)
            device_uuid = normalize_device_uuid(getattr(props, "uuid", None))
            devices.append(
                {
                    "index": device_index,
                    "name": props.name,
                    "backend": "cuda",
                    "vendor": "NVIDIA",
                    "driver_version": nvml.driver_version or "",
                    "runtime_version": torch.version.cuda or "",
                    "compute_capability": f"{props.major}.{props.minor}",
                    "l2_cache_bytes": int(getattr(props, "L2_cache_size", 0)),
                    "vram_total_mb": round(props.total_memory / (1024 * 1024), 2),
                    "sm_count": int(props.multi_processor_count),
                    **({"device_uuid": device_uuid} if device_uuid else {}),
                }
            )
        devices.append(
            {
                "index": len(devices),
                "name": host["cpu_model"],
                "backend": "cpu",
                "runtime_version": platform.python_version(),
            }
        )

        sample = nvml.sample()
        nvml_summary: dict[str, Any] = {
            "available": nvml.available,
            "gpu_name": nvml.gpu_name or "",
            "driver_version": nvml.driver_version or "",
            "temp_c_start": sample.temp_c,
            "sm_clock_mhz_start": sample.sm_clock_mhz,
            "mem_clock_mhz_start": sample.mem_clock_mhz,
            "power_w_avg": sample.power_w,
            "throttle_reasons": nvml.throttle_reasons(),
        }
        # Strip None entries cleanly
        nvml_summary = {k: v for k, v in nvml_summary.items() if v is not None}
    finally:
        nvml.close()

    return {
        "host": host,
        "devices": devices,
        "nvml_telemetry": nvml_summary,
    }
