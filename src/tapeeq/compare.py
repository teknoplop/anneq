"""Compare decoded tape blocks with a reference tape image, block by block.

A decoded block is matched to the reference block with the same flag byte and length (the
next unused one in tape order); for a match, the bytes that differ are counted. Blocks of
another length are reported as unmatched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tapefmt import parity_ok


@dataclass
class BlockMatch:
    index: int
    length: int
    parity_ok: bool
    ref_index: int | None
    bytes_wrong: int | None          # None: no reference block of this flag and length
    first_wrong: int | None

    @property
    def identical(self) -> bool:
        return self.bytes_wrong == 0


def _differences(a: bytes, b: bytes) -> int:
    return sum(x != y for x, y in zip(a, b))


def match_blocks(decoded: list[bytes], reference: list[bytes]) -> list[BlockMatch]:
    used = set()
    out = []
    for i, block in enumerate(decoded):
        candidates = [j for j, ref in enumerate(reference)
                      if j not in used and len(ref) == len(block) and block[:1] == ref[:1]]
        if not candidates:
            out.append(BlockMatch(i, len(block), parity_ok(block), None, None, None))
            continue
        # prefer the candidate with the fewest differences (copies of a block repeat)
        j = min(candidates, key=lambda c: (_differences(block, reference[c]), c))
        used.add(j)
        diffs = [k for k, (a, b) in enumerate(zip(block, reference[j])) if a != b]
        out.append(BlockMatch(i, len(block), parity_ok(block), j, len(diffs),
                              diffs[0] if diffs else None))
    return out


def slip_map(bits: np.ndarray, ref_bits: np.ndarray, window: int = 4096, search: int = 64
             ) -> list[tuple[int, int, int]]:
    """Where a decoded bit stream loses or gains bits against the reference.

    For each window of decoded bits, the offset into the reference (within +-search of the
    previous window's) that gives the fewest mismatches. Returns (bit index, offset, errors)
    per window; an offset that grows by k means k bits were lost before that window."""
    out, offset = [], 0
    bits = bits.astype(np.int8)
    ref_bits = ref_bits.astype(np.int8)
    for start in range(0, len(bits) - window + 1, window):
        best = None
        for o in range(offset - search, offset + search + 1):
            if start + o < 0 or start + o + window > len(ref_bits):
                continue
            errors = int(np.count_nonzero(bits[start:start + window]
                                          != ref_bits[start + o:start + o + window]))
            if best is None or errors < best[1] or (errors == best[1]
                                                     and abs(o - offset) < abs(best[0] - offset)):
                best = (o, errors)
        if best is None:
            break
        offset = best[0]
        out.append((start, best[0], best[1]))
    return out


def slip_summary(bits: np.ndarray, reference: bytes) -> dict:
    """Bits lost (net offset at the end), number of slip events, and windows with errors
    after alignment, for a decoded block against its reference block."""
    ref_bits = np.unpackbits(np.frombuffer(reference, np.uint8))
    rows = slip_map(np.asarray(bits), ref_bits)
    events = sum(1 for a, b in zip(rows, rows[1:]) if a[1] != b[1])
    dirty = sum(1 for r in rows if r[2] > 0)
    return dict(bits_lost=rows[-1][1] if rows else 0, slip_events=events, dirty_windows=dirty,
                windows=len(rows))
