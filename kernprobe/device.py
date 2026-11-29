"""Device selection shared by kernel CLI and MCP commands."""

from contextlib import nullcontext
import re
from uuid import UUID

import torch


class DeviceSelectionError(ValueError):
    def __init__(self, code: str, requested: str | int, message: str):
        super().__init__(message)
        self.details = {"code": code, "requested_device": requested, "message": message}


def normalize_device_uuid(value: object) -> str | None:
    if value is None:
        return None
    try:
        return str(UUID(str(value).lower().removeprefix("gpu-")))
    except ValueError:
        return None


def artifact_device_uuid(record: dict) -> str | None:
    """Read the UUID from either companion artifact field, checking agreement."""
    uuids = set()
    for field in ("uuid", "device_uuid"):
        if record.get(field) not in (None, ""):
            value = normalize_device_uuid(record[field])
            if value is None:
                raise ValueError(f"Invalid device UUID in {field}")
            uuids.add(value)
    if len(uuids) > 1:
        raise ValueError("Conflicting uuid and device_uuid")
    return next(iter(uuids), None)


def resolve_device(requested: str | int) -> torch.device:
    value = str(requested)
    if value == "cpu":
        return torch.device("cpu")
    cuda_available = torch.cuda.is_available()
    if value == "auto":
        return torch.device("cuda:0" if cuda_available else "cpu")
    match = re.fullmatch(r"(?:cuda(?::([0-9]+))?|([0-9]+))", value)
    if match is None:
        raise DeviceSelectionError("invalid_device", requested, "Use auto, cpu, cuda, cuda:N, or a CUDA device index")
    if not cuda_available:
        raise DeviceSelectionError("cuda_unavailable", requested, f"CUDA was requested ({value}) but is unavailable")
    index = int(match[1] or match[2] or 0)
    if index >= torch.cuda.device_count():
        raise DeviceSelectionError("cuda_device_unavailable", requested, f"CUDA device {index} is unavailable")
    return torch.device("cuda", index)


def device_context(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def device_metadata(requested: str | int, device: torch.device, **gpu_checks: bool | str) -> dict:
    return {
        "requested_device": str(requested),
        "resolved_device": str(device),
        "resolved_backend": device.type,
        "skipped_gpu_checks": [
            {"check": name, "reason": "Resolved device is CPU" if device.type == "cpu" else check}
            for name, check in gpu_checks.items() if check and (device.type == "cpu" or isinstance(check, str))
        ],
    }


def graph_split_status(requested: bool, entries: list[dict]) -> bool | str:
    if requested and any("graph_split" not in entry["timing"] for entry in entries):
        return "CUDA Graph timing could not be collected for every benchmark"
    return requested
