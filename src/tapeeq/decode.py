"""Tape WAV -> blocks, with and without the adaptive equaliser, with retries and repair.

    uv run src/tapeeq/decode.py tape.wav -o tape.tzx [--tap tape.tap] [--json report.json]

Per block:
1. Plain slicer on the raw signal (the in-repo "standard" decoder).
2. Equaliser decoder: the block's stretch of signal goes through the RLS/DFE front end,
   trained on its pilot, and then through the same slicer. If the block fails its parity,
   the other configurations in RETRY_LADDER are tried in order until one passes.
3. If no configuration passes, the best attempt (the one with the right length and the
   fewest suspect bits) gets parity repair (repair.py); a repaired block is reported as such,
   never as clean.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tapeeq.equaliser import Decisions, EqualiserConfig, equalise  # noqa: E402
from tapeeq.repair import plausible, repair_block  # noqa: E402
from tapeeq.slicer import CPU_HZ, DecodedBlock, decode_signal  # noqa: E402
from tapeeq.tapefmt import describe, write_tap, write_tzx  # noqa: E402
from tapeeq.wavio import read_wav  # noqa: E402

BASE = EqualiserConfig()
RETRY_LADDER = [
    BASE,                                             # RLS, the anneq winner on these channels
    BASE.with_(kind="dfe"),
    BASE.with_(forget=0.99),                          # faster tracking (dropouts)
    BASE.with_(kind="dfe", forget=0.99),
    BASE.with_(window_ms=0.5),
    BASE.with_(target_khz=3.0),
    BASE.with_(agc_ms=0.0),
    BASE.with_(hysteresis=0.05),
    BASE.with_(hysteresis=0.3),
    BASE.with_(passes=3, forget=0.995),
]


@dataclass
class BlockResult:
    index: int
    start_s: float
    expected_len: int | None           # from the header in front of it, if any
    raw: bytes
    raw_ok: bool
    eq: bytes = b""
    eq_ok: bool = False
    eq_config: str = ""
    attempts: int = 0
    repaired: bytes = b""
    repair_note: str = ""
    final: bytes = b""
    status: str = ""                   # clean-raw / clean-eq / repaired / failed

    def to_json(self) -> dict:
        return dict(index=self.index, start_s=round(self.start_s, 3),
                    expected_len=self.expected_len, raw_len=len(self.raw), raw_ok=self.raw_ok,
                    eq_len=len(self.eq), eq_ok=self.eq_ok, eq_config=self.eq_config,
                    attempts=self.attempts, repair_note=self.repair_note,
                    final_len=len(self.final), status=self.status,
                    describe=describe(self.final) if self.final else "")


def downsample(x: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    """96 kHz and 48 kHz recordings are halved: a 0 bit's half-pulse (244 us) is still
    ten samples or more, and the RLS cost goes with the square of the window."""
    while rate > 50_000:
        x = sps.resample_poly(x, 1, 2)
        rate //= 2
    return x, rate


def _pick(blocks: list[DecodedBlock], near: float, rate: int) -> DecodedBlock | None:
    near_blocks = [b for b in blocks if abs(b.start_sample - near) < 0.5 * rate]
    return max(near_blocks, key=lambda b: len(b.data)) if near_blocks else None


def _score(block: DecodedBlock | None, expected: int | None) -> tuple:
    """Rank failed attempts for repair: right length first, then fewest close decisions."""
    if block is None:
        return (False, -1, 0.0)
    right_length = expected is None or len(block.data) == expected
    close = float(np.sum(np.abs(block.bit_margin) < 0.15))
    return (right_length, len(block.data), -close)


def decisions_of(block: DecodedBlock, offset: float, rate: int) -> Decisions:
    """The slicer's bit decisions as equaliser training input, relative to a segment that
    starts at sample `offset`. Glitches (dropouts the reader skipped) are not learnt from."""
    starts = block.bit_edges[:-1] - offset
    spans = []
    for bit_index, length_t in block.glitches:
        after = block.bit_edges[min(bit_index, len(block.bit_edges) - 1)] - offset
        length = length_t * rate / CPU_HZ
        margin = 2 * 1710 * rate / CPU_HZ
        spans.append((after - length - margin, after + margin))
    return Decisions(starts, block.bits[: len(starts)], block.end_sample - offset, block.speed,
                     spans)


def equalise_and_slice(segment, rate, pilot, raw_rel: DecodedBlock, expected, cfg):
    """Pass 1 learns from the raw slicer's decisions, each further pass from the previous
    pass's. Returns the best block found (parity-clean first)."""
    decisions = decisions_of(raw_rel, 0.0, rate)
    best = None
    for _ in range(cfg.passes):
        y = equalise(segment, rate, pilot, cfg, decisions)
        block = _pick(decode_signal(y, rate, hysteresis=cfg.hysteresis,
                                    first_expected_len=expected),
                      raw_rel.start_sample, rate)
        if block is None:
            break
        if block.parity_ok and plausible(block, expected):
            return block
        if best is None or _score(block, expected) > _score(best, expected):
            best = block
        decisions = decisions_of(block, 0.0, rate)
    return best


def decode_wav(path: Path, channel: str = "mix", ladder=RETRY_LADDER, repair: bool = True,
               eq_all: bool = True, log=print) -> list[BlockResult]:
    x, rate = read_wav(path, channel)
    x, rate = downsample(x - np.mean(x), rate)
    raw_blocks = decode_signal(x, rate)
    results: list[BlockResult] = []
    for i, raw in enumerate(raw_blocks):
        start = max(0, int(raw.start_sample - 0.05 * rate))
        stop = int(raw_blocks[i + 1].start_sample - 0.01 * rate) if i + 1 < len(raw_blocks) \
            else len(x)
        segment = x[start:stop]
        expected = raw.expected_len
        # the raw block again, decoded on the segment alone so its times are segment-relative
        raw_rel = _pick(decode_signal(segment, rate, first_expected_len=expected),
                        raw.start_sample - start, rate) or raw
        pilot = raw_rel.pilot_edges
        result = BlockResult(i, raw.start_sample / rate, expected, raw.data, raw.parity_ok)
        best, best_cfg = None, None
        if eq_all or not raw.parity_ok:
            for attempt, cfg in enumerate(ladder, start=1):
                block = equalise_and_slice(segment, rate, pilot, raw_rel, expected, cfg)
                result.attempts = attempt
                if block is not None and block.parity_ok and plausible(block, expected):
                    best, best_cfg = block, cfg
                    break
                if best is None or _score(block, expected) > _score(best, expected):
                    best, best_cfg = block, cfg
        if best is not None:
            result.eq, result.eq_config = best.data, best_cfg.label()
            result.eq_ok = best.parity_ok and plausible(best, expected)
        if result.raw_ok:
            result.final = raw.data
            result.status = "clean" if result.eq_ok else "clean-raw-only"
        elif result.eq_ok:
            result.final, result.status = result.eq, "clean-eq"
        else:
            candidates = [b for b in (best, raw) if b is not None]
            repaired, note = None, "not tried"
            if repair:
                for candidate in sorted(candidates, key=lambda b: _score(b, expected),
                                        reverse=True):
                    repaired, note = repair_block(candidate, expected)
                    if repaired is not None:
                        break
            if repaired is not None:
                result.repaired, result.repair_note = repaired, note
                result.final, result.status = repaired, "repaired"
            else:
                result.repair_note = note
                result.final = max((b.data for b in candidates), key=len)
                result.status = "failed"
        log(f"  {i:2d} {result.start_s:7.2f}s {result.status:15s} raw {len(raw.data):6d}"
            f"{' ok' if raw.parity_ok else ' --'}  eq {len(result.eq):6d}"
            f"{' ok' if result.eq_ok else ' --'} after {result.attempts:2d} "
            f"{result.eq_config:34s} {describe(result.final)} {result.repair_note}")
        results.append(result)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav", type=Path)
    parser.add_argument("-o", "--tzx", type=Path)
    parser.add_argument("--tap", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--raw-tzx", type=Path, help="also write the plain slicer's blocks")
    parser.add_argument("--eq-tzx", type=Path, help="also write the equaliser's blocks")
    parser.add_argument("--channel", default="mix", choices=["mix", "left", "right"])
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--only-failed", action="store_true",
                        help="equalise only blocks the plain slicer fails")
    args = parser.parse_args(argv)
    print(args.wav)
    results = decode_wav(args.wav, args.channel, repair=not args.no_repair,
                         eq_all=not args.only_failed)
    finals = [r.final for r in results if r.final]
    if args.tzx:
        write_tzx(args.tzx, finals, text=f"Decoded by anneq tapeeq from {args.wav.name}")
    if args.tap:
        write_tap(args.tap, finals)
    if args.raw_tzx:
        write_tzx(args.raw_tzx, [r.raw for r in results if r.raw])
    if args.eq_tzx:
        write_tzx(args.eq_tzx, [r.eq or r.raw for r in results if r.eq or r.raw])
    if args.json:
        args.json.write_text(json.dumps([r.to_json() for r in results], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
