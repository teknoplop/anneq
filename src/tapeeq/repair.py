"""Last-resort repair of a block that failed its parity, from the slicer's soft information.

The parity byte is the XOR of the flag and data bytes, so the XOR of a received block (its
syndrome) shows which bit positions (0-7) hold an odd number of errors, but not in which byte.
The slicer keeps, for every bit, how far its pulse-pair sum was from the threshold. If a bit
was misread because its pair sum crossed the threshold, it is likely the closest call at its
bit position; flipping it is the single-error correction this code allows.

A repaired block passes parity by construction, so parity no longer checks it: the result is
reported as "repaired", never as clean, and only taken when each flipped bit was a clear
closest call. It cannot repair lost or extra bits (a slip), which is what dropouts cause.
"""
from __future__ import annotations

import numpy as np

from .slicer import DecodedBlock

MAX_FLIPS = 2            # syndrome bits (bit positions) the repair may correct
CLOSE = 0.15             # a flipped bit's |margin| must be below this ...
CLEAR = 2.0              # ... and this many times smaller than the next closest at its position


def plausible(block: DecodedBlock, expected: int | None, max_close: float = 0.02) -> bool:
    """A sanity test for blocks from retries: right length (and at least 3 bytes), and few
    close bit decisions, and no data left over after the header's length.
    A decode that has slipped by half a bit pairs halves of neighbouring bits, whose sums sit
    near the threshold, so a block full of close calls is garbage even if its parity happens
    to pass (1 chance in 256 per attempt)."""
    if expected is not None and len(block.data) != expected:
        return False
    if len(block.data) < 3:          # flag, at least one byte, parity: shorter is noise
        return False
    if block.tail_pulses > 2:        # data went on past the header's length: a bit was added
        return False
    close = np.count_nonzero(np.abs(block.bit_margin) < CLOSE)
    return close <= max(2, max_close * len(block.bit_margin))


def repair_block(block: DecodedBlock, expected: int | None) -> tuple[bytes | None, str]:
    """Return (repaired bytes, note) or (None, reason)."""
    data = bytearray(block.data)
    if expected is not None and len(data) != expected:
        return None, f"length {len(data)} != {expected} (bits lost or gained)"
    if not plausible(block, expected, max_close=0.05):
        return None, "too many close decisions (slipped)"
    syndrome = 0
    for byte in data:
        syndrome ^= byte
    if syndrome == 0:
        return bytes(data), "parity already clean"
    positions = [p for p in range(8) if syndrome >> (7 - p) & 1]   # p = 0 is the MSB
    if len(positions) > MAX_FLIPS:
        return None, f"{len(positions)} bit positions in error"
    n_bits = len(data) * 8
    margins = np.abs(block.bit_margin[:n_bits])
    flips = []
    for p in positions:
        candidates = np.arange(p, n_bits, 8)
        order = candidates[np.argsort(margins[candidates])]
        best = order[0]
        runner_up = margins[order[1]] if len(order) > 1 else np.inf
        if margins[best] >= CLOSE or runner_up < CLEAR * margins[best]:
            return None, f"no clear closest call at bit position {p}"
        flips.append(int(best))
    for bit in flips:
        data[bit // 8] ^= 0x80 >> (bit % 8)
    return bytes(data), "flipped bit(s) " + ", ".join(
        f"{b // 8}.{b % 8} (margin {block.bit_margin[b]:+.2f})" for b in flips)
