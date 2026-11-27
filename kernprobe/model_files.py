"""Read the GGUF metadata needed for model discovery and prompt formatting."""

import os
import struct
from collections.abc import Iterator
from pathlib import Path


def _gguf_strings(model: Path, wanted: bytes) -> Iterator[bytes]:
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
                    if key == wanted:
                        reader = (read_string() for _ in range(count))
                        yield from reader
                        return
                    for _ in range(count):
                        length, = unpack("<Q")
                        stream.seek(length, os.SEEK_CUR)
                else:
                    stream.seek(scalar_sizes[kind] * count, os.SEEK_CUR)
        except (struct.error, KeyError, OverflowError) as exc:
            raise ValueError("Invalid GGUF metadata") from exc


def gguf_has_chatml(model: Path) -> bool:
    markers = {b"<|im_start|>", b"<|im_end|>"}
    for token in _gguf_strings(model, b"tokenizer.ggml.tokens"):
        markers.discard(token)
        if not markers:
            return True
    return False


def is_gguf_projector(path: Path) -> bool:
    if path.suffix.lower() != ".gguf":
        return False
    if "mmproj" in path.stem.lower():
        return True
    try:
        values = _gguf_strings(path, b"general.architecture")
        try:
            return next(values, None) in {b"clip", b"mmproj", b"siglip"}
        finally:
            values.close()
    except (OSError, ValueError):
        return False
