"""kernprobe: Cross-API GPU kernel differential verification & anti-noise microbenchmark platform."""

__version__ = "0.2.0"

from kernprobe.schema import SCHEMA_PATH, load_schema, validate_report

__all__ = ["__version__", "SCHEMA_PATH", "load_schema", "validate_report"]
