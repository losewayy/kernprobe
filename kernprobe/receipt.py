"""Capture generation provenance and locate the first token mismatch."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

from kernprobe.device import normalize_device_uuid
from kernprobe.schema import validate_token_ids

RECEIPT_SCHEMA = "kernprobe.receipt.v1"


def _metadata(data: dict) -> dict:
    keys = ("git_commit", "build", "device_uuid", "template", "sampling", "seed")
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError("Missing receipt metadata: " + ", ".join(missing))
    metadata = {key: data[key] for key in keys}
    for key in ("git_commit", "template"):
        if not isinstance(metadata[key], str) or not metadata[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    for key in ("build", "sampling"):
        if not isinstance(metadata[key], dict):
            raise ValueError(f"{key} must be a JSON object")
    if metadata["seed"] is not None and type(metadata["seed"]) is not int:
        raise ValueError("seed must be an integer or null")
    if metadata["device_uuid"] is not None:
        metadata["device_uuid"] = normalize_device_uuid(metadata["device_uuid"])
        if metadata["device_uuid"] is None:
            raise ValueError("device_uuid must be a UUID or null")
    return metadata


def _token_sequences(run: dict) -> tuple[list[int], list[int]]:
    schema = run.get("schema")
    if schema is not None and schema != RECEIPT_SCHEMA:
        raise ValueError(f"Unsupported receipt schema: {schema}")
    fields = ("prompt_token_ids", "committed_token_ids") if schema else ("prompt_ids", "generated_ids")
    prompt, committed = fields
    return validate_token_ids(run.get(prompt), prompt), validate_token_ids(run.get(committed), committed)


def make_receipt(model: str | Path, run: dict, metadata: dict) -> dict:
    """Record a model file's exact SHA-256 and the metadata supplied by the run producer."""
    prompt, committed = _token_sequences(run)
    metadata = deepcopy(_metadata(metadata))
    with Path(model).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema": RECEIPT_SCHEMA, "model_sha256": digest, **metadata,
        "prompt_token_ids": prompt.copy(), "committed_token_ids": committed.copy(),
    }


def first_token_divergence(
    base: list[int], target: list[int], *, sequence: str, context: int = 4,
) -> dict | None:
    """Return a zero-based index and up to context tokens on either side."""
    if type(context) is not int or context < 0:
        raise ValueError("context must be a nonnegative integer")
    for index, (a, b) in enumerate(zip_longest(base, target)):
        if a != b:
            start, end = max(0, index - context), index + context + 1
            return {
                "sequence": sequence, "index": index, "base_token_id": a, "target_token_id": b,
                "context_start": start, "base_context": base[start:end], "target_context": target[start:end],
            }
    return None


def _provenance(run: dict) -> dict | None:
    if run.get("schema") != RECEIPT_SCHEMA:
        return None
    digest = run.get("model_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("model_sha256 must be a lowercase SHA-256 digest")
    return {"model_sha256": digest, **_metadata(run)}


def diff_receipts(base: dict, target: dict, *, context: int = 4) -> dict:
    """Find the earliest prompt or committed-token mismatch in receipts or engine runs."""
    prompt_a, committed_a = _token_sequences(base)
    prompt_b, committed_b = _token_sequences(target)
    first = first_token_divergence(prompt_a, prompt_b, sequence="prompt", context=context)
    if first is None:
        first = first_token_divergence(committed_a, committed_b, sequence="committed", context=context)
    a, b = _provenance(base), _provenance(target)
    changes = None
    if a is not None and b is not None:
        changes = {key: {"base": a[key], "target": b[key]} for key in a if a[key] != b[key]}
    return {"tokens_match": first is None, "first_token_divergence": first, "metadata_differences": changes}


def format_token_divergence(row: dict) -> str:
    return (
        f"First divergence at {row['sequence']} token index **{row['index']}**.\n\n"
        f"- Base tokens from index {row['context_start']}: `{row['base_context']}`\n"
        f"- Target tokens from index {row['context_start']}: `{row['target_context']}`\n"
    )
