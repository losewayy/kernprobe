"""Schema loading, validation, and report construction for bench_report.v1.json."""

from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path
from typing import Any

_PACKAGE_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = _PACKAGE_DIR / "schemas" / "bench_report.v1.json"
if not SCHEMA_PATH.is_file():
    SCHEMA_PATH = _PACKAGE_DIR.parent / "schemas" / "bench_report.v1.json"


def has_valid_timing(entry: dict[str, Any]) -> bool:
    timing = entry.get("timing")
    if not isinstance(timing, dict):
        return False
    count, median = timing.get("samples_count"), timing.get("median")
    number = finite_number(median)
    return _is_int(count) and count > 0 and number is not None and number > 0


def finite_number(value: object) -> float | None:
    """Return a finite binary64 value for a JSON number."""
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            return None
        if math.isfinite(number):
            return number
    return None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _parse_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {value}")
    return number


def loads_strict_json(raw: str | bytes) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant, parse_float=_parse_json_float)


def read_json_object(path: Path | str) -> dict[str, Any]:
    data = loads_strict_json(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def validate_token_ids(value: object, field: str) -> list[int]:
    if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
        raise ValueError(f"{field} must be an array of nonnegative integer token IDs")
    return value


def load_schema(path: Path | str | None = None) -> dict[str, Any]:
    """Load the canonical bench_report.v1.json schema."""
    target = Path(path) if path is not None else SCHEMA_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return (isinstance(val, (int, float)) and not isinstance(val, bool))


def _check_type(val: Any, expected: str | list[str]) -> bool:
    types = [expected] if isinstance(expected, str) else expected
    for t in types:
        if t == "null" and val is None:
            return True
        if t == "boolean" and isinstance(val, bool):
            return True
        if t == "integer" and _is_int(val):
            return True
        if t == "number" and _is_num(val):
            return True
        if t == "string" and isinstance(val, str):
            return True
        if t == "array" and isinstance(val, list):
            return True
        if t == "object" and isinstance(val, dict):
            return True
    return False


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _validate_node(
    val: Any,
    schema: dict[str, Any],
    root: dict[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in schema:
        schema = _resolve_ref(schema["$ref"], root)

    if "const" in schema and val != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {val!r}")
        return

    if "enum" in schema and val not in schema["enum"]:
        errors.append(f"{path}: value {val!r} not in enum {schema['enum']!r}")
        return

    if "type" in schema and not _check_type(val, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']!r}, got {type(val).__name__}")
        return

    if isinstance(val, str):
        if "minLength" in schema and len(val) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if schema.get("format") == "date-time":
            try:
                _dt.datetime.fromisoformat(val.replace("Z", "+00:00"))
            except ValueError:
                errors.append(f"{path}: invalid ISO-8601 date-time {val!r}")

    if _is_num(val):
        if "minimum" in schema and val < schema["minimum"]:
            errors.append(f"{path}: {val} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {val} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and val > schema["maximum"]:
            errors.append(f"{path}: {val} > maximum {schema['maximum']}")

    if isinstance(val, list):
        if "minItems" in schema and len(val) < schema["minItems"]:
            errors.append(f"{path}: array length {len(val)} < minItems {schema['minItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                _validate_node(item, item_schema, root, f"{path}[{idx}]", errors)

    if isinstance(val, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in val:
                errors.append(f"{path}: missing required key {req!r}")
        add_props = schema.get("additionalProperties", True)
        for k, v in val.items():
            if k in props:
                _validate_node(v, props[k], root, f"{path}.{k}", errors)
            elif add_props is False:
                errors.append(f"{path}: unexpected additionalProperty {k!r}")
            elif isinstance(add_props, dict):
                _validate_node(v, add_props, root, f"{path}.{k}", errors)


def validate_report(report: dict[str, Any], schema_path: Path | str | None = None) -> list[str]:
    """Validate a report dictionary against bench_report.v1.json.

    Returns a list of validation error strings (empty when valid).
    """
    schema = load_schema(schema_path)
    errors: list[str] = []
    _validate_node(report, schema, schema, "$", errors)
    return errors


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
