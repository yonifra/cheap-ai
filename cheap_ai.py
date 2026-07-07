from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import struct
import zlib


_PNG = b"\x89PNG\r\n\x1a\n"
_MAGIC = b"CAI1"
_INSTRUCTIONS = (
    "The attached PNG stores a cheap-ai payload. Read RGBA bytes row-major, "
    "strip padding after the CAI1 header and 4-byte big-endian length, then "
    "zlib-decompress the bytes as UTF-8 text."
)


@dataclass(frozen=True)
class EncodedPrompt:
    png: bytes
    instructions: str


def encode(text: str) -> EncodedPrompt:
    compressed = zlib.compress(text.encode())
    payload = _MAGIC + len(compressed).to_bytes(4, "big") + compressed
    pixels = math.ceil(len(payload) / 4)
    width = math.ceil(math.sqrt(pixels))
    height = math.ceil(pixels / width)
    rows = []
    data = payload.ljust(width * height * 4, b"\0")

    for y in range(height):
        start = y * width * 4
        rows.append(b"\0" + data[start : start + width * 4])

    return EncodedPrompt(
        _png(width, height, zlib.compress(b"".join(rows))),
        _INSTRUCTIONS,
    )


def decode(png: bytes) -> str:
    width, height, image = _read_png(png)
    stride = width * 4
    if len(image) != height * (stride + 1):
        raise ValueError("truncated PNG image data")

    data = bytearray()

    for y in range(height):
        start = y * (stride + 1)
        if image[start] != 0:
            raise ValueError("unsupported PNG filter")
        data.extend(image[start + 1 : start + 1 + stride])

    if data[:4] != _MAGIC:
        raise ValueError("not a cheap-ai payload")

    size = int.from_bytes(data[4:8], "big")
    if 8 + size > len(data):
        raise ValueError("truncated cheap-ai payload")
    return zlib.decompress(bytes(data[8 : 8 + size])).decode()


def compare_usage(raw_response: Mapping, encoded_response: Mapping) -> dict[str, float | int]:
    raw = _usage_tokens(raw_response)
    encoded = _usage_tokens(encoded_response)
    saved = raw - encoded
    return {
        "raw": raw,
        "encoded": encoded,
        "saved": saved,
        "saved_percent": round(saved / raw * 100, 2) if raw else 0,
    }


def _usage_tokens(response: Mapping) -> int:
    try:
        usage = response["usage"]
    except (KeyError, TypeError) as exc:
        raise ValueError("response must contain usage") from exc

    if "total_tokens" in usage:
        return int(usage["total_tokens"])

    for input_key, output_key in (
        ("input_tokens", "output_tokens"),
        ("prompt_tokens", "completion_tokens"),
    ):
        if input_key in usage and output_key in usage:
            return int(usage[input_key]) + int(usage[output_key])

    raise ValueError("usage must contain token totals")


def _chunk(kind: bytes, data: bytes = b"") -> bytes:
    return (
        len(data).to_bytes(4, "big")
        + kind
        + data
        + zlib.crc32(kind + data).to_bytes(4, "big")
    )


def _png(width: int, height: int, image: bytes) -> bytes:
    return b"".join(
        [
            _PNG,
            _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)),
            _chunk(b"IDAT", image),
            _chunk(b"IEND"),
        ]
    )


def _read_png(png: bytes) -> tuple[int, int, bytes]:
    if not png.startswith(_PNG):
        raise ValueError("not a PNG")

    pos = len(_PNG)
    width = height = 0
    parts = []

    while pos + 12 <= len(png):
        size = int.from_bytes(png[pos : pos + 4], "big")
        if pos + 12 + size > len(png):
            raise ValueError("truncated PNG chunk")
        kind = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + size]
        crc = int.from_bytes(png[pos + 8 + size : pos + 12 + size], "big")
        pos += 12 + size

        if zlib.crc32(kind + data) != crc:
            raise ValueError("bad PNG chunk CRC")
        if kind == b"IHDR":
            width, height, depth, color, *_ = struct.unpack(">IIBBBBB", data)
            if (depth, color) != (8, 6):
                raise ValueError("unsupported PNG format")
        elif kind == b"IDAT":
            parts.append(data)
        elif kind == b"IEND":
            break

    if not width or not parts:
        raise ValueError("missing PNG data")

    return width, height, zlib.decompress(b"".join(parts))
