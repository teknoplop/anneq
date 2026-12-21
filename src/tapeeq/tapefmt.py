"""ZX Spectrum tape image formats: TAP and TZX.

A tape block, as the ROM loader sees it, is a flag byte, the payload and an XOR parity byte
over all the bytes before it. Both formats store that whole byte string per block; TAP adds
a 2-byte length, TZX wraps it in typed blocks (0x10 standard speed, 0x11 turbo, ...).

Only what the tape decoder needs is implemented: reading the data blocks of either format
(other TZX block types are skipped by their length) and writing standard-speed blocks.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path


def xor_parity(data: bytes) -> int:
    parity = 0
    for byte in data:
        parity ^= byte
    return parity


def parity_ok(block: bytes) -> bool:
    """A loaded block is good when the XOR of all its bytes, the parity byte included, is 0."""
    return len(block) >= 2 and xor_parity(block) == 0


def describe(block: bytes) -> str:
    """One-line description: 'header Bytes "LYNX" 49152' or 'data 49154'."""
    if len(block) == 19 and block[0] == 0x00:
        kinds = {0: "Program", 1: "Num array", 2: "Char array", 3: "Bytes"}
        kind = kinds.get(block[1], f"type{block[1]}")
        name = block[2:12].decode("latin-1").rstrip()
        length = struct.unpack_from("<H", block, 12)[0]
        return f'header {kind} "{name}" {length}'
    flag = block[0] if block else -1
    return f"flag {flag:02X} len {len(block)}"


@dataclass
class TapeBlock:
    data: bytes                       # flag + payload + parity, as the ROM loads it
    pause_ms: int = 1000
    source: str = ""                  # e.g. "TZX 0x10"
    timings: dict = field(default_factory=dict)  # turbo block pulse lengths, if any


def read_tap(path: Path) -> list[TapeBlock]:
    raw = Path(path).read_bytes()
    blocks, pos = [], 0
    while pos + 2 <= len(raw):
        length = struct.unpack_from("<H", raw, pos)[0]
        blocks.append(TapeBlock(raw[pos + 2: pos + 2 + length], source="TAP"))
        pos += 2 + length
    return blocks


def write_tap(path: Path, blocks: list[bytes]) -> None:
    out = bytearray()
    for block in blocks:
        out += struct.pack("<H", len(block)) + block
    Path(path).write_bytes(bytes(out))


def _length_after_id(raw: bytes, pos: int, block_id: int) -> int:
    """Byte length of a TZX block body (after its ID byte) for the types that carry no data
    the decoder needs. Raises on unknown IDs, as the TZX format cannot skip those safely."""
    u8 = lambda off: raw[pos + off]
    u16 = lambda off: struct.unpack_from("<H", raw, pos + off)[0]
    u24 = lambda off: int.from_bytes(raw[pos + off: pos + off + 3], "little")
    u32 = lambda off: struct.unpack_from("<I", raw, pos + off)[0]
    fixed = {0x12: 4, 0x20: 2, 0x21: None, 0x22: 0, 0x23: 2, 0x24: 2, 0x25: 0, 0x27: 0, 0x2A: 4,
             0x2B: 5}
    if block_id in fixed and fixed[block_id] is not None:
        return fixed[block_id]
    if block_id == 0x13:
        return 1 + 2 * u8(0)
    if block_id in (0x21, 0x30):
        return 1 + u8(0)
    if block_id == 0x26:
        return 2 + 2 * u16(0)
    if block_id == 0x28 or block_id == 0x32:
        return 2 + u16(0)
    if block_id == 0x31:
        return 2 + u8(1)
    if block_id == 0x33:
        return 1 + 3 * u8(0)
    if block_id == 0x35:
        return 20 + u32(16)
    if block_id == 0x5A:
        return 9
    if block_id == 0x15:
        return 8 + u24(5)
    if block_id in (0x18, 0x19, 0x2B):
        return 4 + u32(0)
    raise ValueError(f"TZX block type 0x{block_id:02X} at offset {pos - 1} not supported")


def read_tzx(path: Path) -> list[TapeBlock]:
    raw = Path(path).read_bytes()
    if raw[:8] != b"ZXTape!\x1a":
        raise ValueError(f"{path}: not a TZX file")
    blocks, pos = [], 10
    while pos < len(raw):
        block_id = raw[pos]
        pos += 1
        if block_id == 0x10:
            pause, length = struct.unpack_from("<HH", raw, pos)
            blocks.append(TapeBlock(raw[pos + 4: pos + 4 + length], pause, "TZX 0x10"))
            pos += 4 + length
        elif block_id == 0x11:
            pilot, sync1, sync2, zero, one, pilot_count, used_bits, pause = struct.unpack_from(
                "<HHHHHHBH", raw, pos)
            length = int.from_bytes(raw[pos + 15: pos + 18], "little")
            timings = dict(pilot=pilot, sync1=sync1, sync2=sync2, zero=zero, one=one,
                           pilot_count=pilot_count, used_bits=used_bits)
            blocks.append(TapeBlock(raw[pos + 18: pos + 18 + length], pause, "TZX 0x11", timings))
            pos += 18 + length
        elif block_id == 0x14:
            length = int.from_bytes(raw[pos + 7: pos + 10], "little")
            blocks.append(TapeBlock(raw[pos + 10: pos + 10 + length], source="TZX 0x14"))
            pos += 10 + length
        else:
            pos += _length_after_id(raw, pos, block_id)
    return blocks


def read_tape(path: Path) -> list[TapeBlock]:
    path = Path(path)
    return read_tap(path) if path.suffix.lower() == ".tap" else read_tzx(path)


def write_tzx(path: Path, blocks: list[bytes], pause_ms: int = 1000, text: str = "") -> None:
    """Standard-speed TZX (v1.20). Blocks that failed parity are written as they were read;
    a loader or emulator will then report the tape error at the same place a Spectrum would."""
    out = bytearray(b"ZXTape!\x1a\x01\x14")
    if text:
        encoded = text.encode("latin-1", "replace")[:255]
        out += bytes([0x30, len(encoded)]) + encoded
    for block in blocks:
        out += bytes([0x10]) + struct.pack("<HH", pause_ms, len(block)) + block
    Path(path).write_bytes(bytes(out))
