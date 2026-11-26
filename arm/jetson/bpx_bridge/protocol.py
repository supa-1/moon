"""Bounded, checksummed ASCII framing shared with the STM32 firmware."""
from __future__ import annotations

from dataclasses import dataclass
import re

MAX_FRAME_BYTES = 160
MAX_SEQUENCE = 2147483647
TOKEN = re.compile(r"^[A-Z][A-Z0-9_]*$")


class ProtocolError(ValueError):
    pass


def crc16(data: bytes) -> int:
    value = 0xFFFF
    for byte in data:
        value ^= byte << 8
        for _ in range(8):
            value = ((value << 1) ^ 0x1021) & 0xFFFF if value & 0x8000 else (value << 1) & 0xFFFF
    return value


@dataclass(frozen=True)
class Frame:
    seq: int
    kind: str
    fields: tuple[str, ...] = ()


def encode(frame: Frame) -> bytes:
    if not isinstance(frame.seq, int) or isinstance(frame.seq, bool) or not 1 <= frame.seq <= MAX_SEQUENCE:
        raise ProtocolError("Sequence must be in 1..2147483647")
    if not TOKEN.fullmatch(frame.kind):
        raise ProtocolError("Invalid message type")
    fields = ["BPX", "1", str(frame.seq), frame.kind]
    for value in frame.fields:
        if not isinstance(value, str) or not value or any(ord(c) < 33 or ord(c) > 126 or c in ",$*" for c in value):
            raise ProtocolError("Invalid field")
        fields.append(value)
    body = ",".join(fields).encode("ascii")
    wire = b"$" + body + ("*%04X\n" % crc16(body)).encode("ascii")
    if len(wire) > MAX_FRAME_BYTES:
        raise ProtocolError("Frame too long")
    return wire


def decode(wire: bytes) -> Frame:
    if not wire.endswith(b"\n") or len(wire) > MAX_FRAME_BYTES:
        raise ProtocolError("Unterminated or oversized frame")
    raw = wire[:-1]
    if raw.endswith(b"\r"):
        raw = raw[:-1]
    if not raw.startswith(b"$") or raw.count(b"*") != 1:
        raise ProtocolError("Bad frame delimiters")
    body, checksum = raw[1:].split(b"*")
    if not re.fullmatch(rb"[0-9A-Fa-f]{4}", checksum):
        raise ProtocolError("Bad checksum syntax")
    if crc16(body) != int(checksum, 16):
        raise ProtocolError("CRC mismatch")
    try:
        parts = body.decode("ascii").split(",")
    except UnicodeDecodeError as exc:
        raise ProtocolError("Non-ASCII frame") from exc
    if len(parts) < 4 or parts[:2] != ["BPX", "1"] or not re.fullmatch(r"[0-9]+", parts[2]):
        raise ProtocolError("Invalid protocol header")
    frame = Frame(int(parts[2]), parts[3], tuple(parts[4:]))
    # Reuse all field and range checks, allowing CRLF on received frames.
    encode(frame)
    return frame


class StreamDecoder:
    """Recovers after garbage, CRC errors, fragmentation and oversized packets."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.rejected = 0

    def feed(self, data: bytes) -> list[Frame]:
        frames = []
        for byte in data:
            if byte == ord("$"):
                self.buffer.clear()
                self.buffer.append(byte)
                continue
            if not self.buffer:
                continue
            self.buffer.append(byte)
            if len(self.buffer) > MAX_FRAME_BYTES:
                self.buffer.clear()
                self.rejected += 1
            elif byte == 10:
                try:
                    frames.append(decode(bytes(self.buffer)))
                except ProtocolError:
                    self.rejected += 1
                finally:
                    self.buffer.clear()
        return frames
