from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import sys
import zlib


_PNG = b"\x89PNG\r\n\x1a\n"
_MAGIC = b"CAI1"
_INSTRUCTIONS = (
    "The attached PNG stores a cheap-ai payload. Read RGB bytes row-major and "
    "ignore alpha, strip padding after the CAI1 header and 4-byte big-endian "
    "length, then zlib-decompress the bytes as UTF-8 text."
)


@dataclass(frozen=True)
class EncodedPrompt:
    png: bytes
    instructions: str


def encode(text: str) -> EncodedPrompt:
    compressed = zlib.compress(text.encode())
    payload = _MAGIC + len(compressed).to_bytes(4, "big") + compressed
    pixels = math.ceil(len(payload) / 3)
    width = math.ceil(math.sqrt(pixels))
    height = math.ceil(pixels / width)
    rows = []
    data = payload.ljust(width * height * 3, b"\0")

    for y in range(height):
        start = y * width * 3
        row = bytearray(b"\0")
        for x in range(width):
            pixel = start + x * 3
            row.extend(data[pixel : pixel + 3] + b"\xff")
        rows.append(bytes(row))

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
        row = image[start + 1 : start + 1 + stride]
        for x in range(width):
            pixel = x * 4
            data.extend(row[pixel : pixel + 3])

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


def compare_copilot_usage(raw_output: str, encoded_output: str) -> dict[str, float | int]:
    raw_input, raw_output_tokens = _copilot_tokens(raw_output)
    encoded_input, encoded_output_tokens = _copilot_tokens(encoded_output)
    report = compare_usage(
        {"usage": {"input_tokens": raw_input, "output_tokens": raw_output_tokens}},
        {"usage": {"input_tokens": encoded_input, "output_tokens": encoded_output_tokens}},
    )
    return report | {
        "raw_input": raw_input,
        "raw_output": raw_output_tokens,
        "encoded_input": encoded_input,
        "encoded_output": encoded_output_tokens,
    }


def format_usage(report: Mapping[str, float | int]) -> str:
    lines = [
        f"Raw tokens: {report['raw']}",
        f"Encoded tokens: {report['encoded']}",
        f"Tokens saved: {report['saved']} ({report['saved_percent']}%)",
    ]

    if "raw_input" in report:
        lines[0] += f" ({report['raw_input']} input, {report['raw_output']} output)"
        lines[1] += f" ({report['encoded_input']} input, {report['encoded_output']} output)"

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack prompts into PNG payloads.")
    commands = parser.add_subparsers(dest="command", required=True)

    encode_cmd = commands.add_parser("encode", help="encode text file to PNG")
    encode_cmd.add_argument("input")
    encode_cmd.add_argument("output")

    decode_cmd = commands.add_parser("decode", help="decode PNG to text file")
    decode_cmd.add_argument("input")
    decode_cmd.add_argument("output")

    compare_cmd = commands.add_parser("compare", help="compare two API response JSON files")
    compare_cmd.add_argument("--json", action="store_true")
    compare_cmd.add_argument("raw")
    compare_cmd.add_argument("encoded")

    compare_copilot_cmd = commands.add_parser("compare-copilot", help="compare two Copilot CLI output files")
    compare_copilot_cmd.add_argument("--json", action="store_true")
    compare_copilot_cmd.add_argument("raw")
    compare_copilot_cmd.add_argument("encoded")

    commands.add_parser("instructions", help="print PNG decoder instructions")

    args = parser.parse_args(argv)

    try:
        if args.command == "encode":
            encoded = encode(Path(args.input).read_text(encoding="utf-8"))
            Path(args.output).write_bytes(encoded.png)
            print(encoded.instructions)
        elif args.command == "decode":
            Path(args.output).write_text(decode(Path(args.input).read_bytes()), encoding="utf-8")
        elif args.command == "compare":
            raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
            encoded = json.loads(Path(args.encoded).read_text(encoding="utf-8"))
            report = compare_usage(raw, encoded)
            print(json.dumps(report, sort_keys=True) if args.json else format_usage(report))
        elif args.command == "compare-copilot":
            raw = Path(args.raw).read_text(encoding="utf-8")
            encoded = Path(args.encoded).read_text(encoding="utf-8")
            report = compare_copilot_usage(raw, encoded)
            print(json.dumps(report, sort_keys=True) if args.json else format_usage(report))
        elif args.command == "instructions":
            print(_INSTRUCTIONS)
    except FileNotFoundError as exc:
        print(f"{exc.filename}: file not found", file=sys.stderr)
        return 1

    return 0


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


def _copilot_tokens(output: str) -> tuple[int, int]:
    found = re.findall(r"(\d+(?:\.\d+)?k?)\s+in,\s+(\d+(?:\.\d+)?k?)\s+out,", output)
    if not found:
        raise ValueError("Copilot output must contain '<tokens> in, <tokens> out,'")

    return (
        sum(_token_number(input_tokens) for input_tokens, _ in found),
        sum(_token_number(output_tokens) for _, output_tokens in found),
    )


def _token_number(value: str) -> int:
    if value.endswith("k"):
        return int(float(value[:-1]) * 1000)
    return int(value)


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


if __name__ == "__main__":
    raise SystemExit(main())
