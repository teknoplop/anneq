"""Pulse-width slicer: signal -> edges -> pulses -> tape blocks -> bytes.

The ZX Spectrum ROM loader (LD-BYTES at 0x0556) times the gaps between edges of the EAR
comparator output. A block is
  pilot:  2168 T half-pulses (8063 of them before a header, 3223 before data), about 807 Hz
  sync:   667 T then 735 T
  data:   each bit is two equal half-pulses, 855 T for a 0 and 1710 T for a 1, MSB first
with T = 1/3.5 MHz. The ROM adds the two halves of a bit and compares the sum with a threshold
about halfway between 1710 and 3420 T, so a bit survives a lot of timing error; what kills a
load is a lost or extra edge, which puts every later bit out of step.

The slicer here does the same with a Schmitt trigger (hysteresis relative to the local
amplitude) and sub-sample interpolated zero-crossing times. It scales every nominal length by
the tape speed measured on each block's pilot, and it keeps the sum of each bit's halves so the
caller can see which decisions were close (soft information for parity repair).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

CPU_HZ = 3_500_000
PILOT_T = 2168
SYNC1_T, SYNC2_T = 667, 735
ZERO_T, ONE_T = 855, 1710
BIT_THRESHOLD_T = (2 * ZERO_T + 2 * ONE_T) / 2   # 2565 T: midpoint of the two pair sums


@njit(cache=True)
def _schmitt_edges(signal, hysteresis):
    """Edge times (fractional sample index of the zero crossing) of a Schmitt trigger.

    The output flips when the signal passes +hysteresis[n] going up or -hysteresis[n] going
    down; the edge is placed at the last zero crossing before that point, interpolated
    linearly between samples, so its timing does not depend on the hysteresis.
    """
    n = signal.shape[0]
    edges = np.empty(n // 2 + 1)
    count = 0
    state = 1 if signal[0] >= 0 else -1
    last_cross = 0.0
    for i in range(1, n):
        previous, current = signal[i - 1], signal[i]
        if (previous < 0) != (current < 0):
            last_cross = (i - 1) + previous / (previous - current)
        if state < 0 and current > hysteresis[i]:
            state = 1
            edges[count] = last_cross
            count += 1
        elif state > 0 and current < -hysteresis[i]:
            state = -1
            edges[count] = last_cross
            count += 1
    return edges[:count]


def moving_rms(signal: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    kernel = np.ones(window) / window
    return np.sqrt(np.convolve(signal * signal, kernel, mode="same"))


def find_edges(signal: np.ndarray, rate: int, hysteresis: float = 0.15,
               envelope_ms: float = 5.0) -> np.ndarray:
    """Edge times in samples. hysteresis is a fraction of the local RMS amplitude."""
    envelope = moving_rms(signal, rate * envelope_ms / 1000)
    floor = 0.02 * np.median(envelope[envelope > 0]) if np.any(envelope > 0) else 1e-6
    return _schmitt_edges(signal, hysteresis * np.maximum(envelope, floor))


@dataclass
class DecodedBlock:
    data: bytes
    start_sample: float               # first pilot edge
    data_start_sample: float          # edge that starts the first data bit
    end_sample: float                 # last data edge
    speed: float                      # measured pilot length / 2168 T (1.0 = nominal)
    pilot_pulses: int
    pilot_edges: np.ndarray = field(repr=False)   # sample times of the pilot edges
    bit_edges: np.ndarray = field(repr=False)     # sample time of each bit's first edge, + final
    bit_margin: np.ndarray = field(repr=False)    # (pair sum - threshold) / threshold, signed
    bits: np.ndarray = field(repr=False)          # decided bits (all, including a partial byte)
    glitches: list = field(default_factory=list)  # (bit index, pulse length T) read through
    expected_len: int | None = None               # from the header before it, if any
    tail_pulses: int = 0                          # data pulses after the expected length

    @property
    def parity_ok(self) -> bool:
        from .tapefmt import parity_ok
        return parity_ok(self.data)


def _next_pilot(lengths_t: np.ndarray, start: int, min_pulses: int, lo: float, hi: float,
                spread: float) -> tuple[int, int] | None:
    """First run [a, b) at or after `start` of at least min_pulses pilot pulses.

    The test is on full periods (a pulse plus the one before it), not single pulses: an offset
    or a click moves one edge, which lengthens one half-period and shortens the next by the
    same amount, but leaves the period alone. A period must lie in [2 lo, 2 hi] T and within
    `spread` of the median of the (up to) 16 periods before it; each half must be at least
    half a nominal pilot pulse.
    """
    n = len(lengths_t)
    periods = np.empty(n)
    periods[0] = 2 * lengths_t[0]
    periods[1:] = lengths_t[1:] + lengths_t[:-1]
    candidate = ((periods > 2 * lo) & (periods < 2 * hi) & (lengths_t > 0.5 * lo)
                 & (lengths_t < 1.5 * hi))
    i = start
    while i < n:
        if not candidate[i]:
            i += 1
            continue
        j = i + 1
        while j < n and candidate[j]:
            reference = np.median(periods[max(i, j - 16): j])
            if abs(periods[j] - reference) > spread * reference:
                break
            j += 1
        if j - i >= min_pulses:
            return i, j
        i = j
    return None


def _merge_spikes(lengths: np.ndarray, starts: np.ndarray, shortest: float
                  ) -> tuple[np.ndarray, np.ndarray]:
    """A click adds two edges: pulse a becomes a, spike, b. Fold any pulse shorter than
    `shortest`, and the one after it, into the pulse before."""
    out_lengths, out_starts = [], []
    k = 0
    while k < len(lengths):
        length = lengths[k]
        start = starts[k]
        k += 1
        while k + 1 < len(lengths) and lengths[k] < shortest:
            length += lengths[k] + lengths[k + 1]
            k += 2
        out_lengths.append(length)
        out_starts.append(start)
    return np.array(out_lengths), np.array(out_starts)


PILOT_LIKE = (0.9, 1.15)               # pilot pulse / (2168 T x block speed), inside a block


def _pilot_like(length_t: float, speed: float) -> bool:
    """Could this pulse be part of the next block's pilot? A 1 bit's half-pulse is 0.79 of a
    pilot pulse, so the window has to be tighter than the one used to find the first pilot."""
    return PILOT_LIKE[0] * PILOT_T * speed < length_t < PILOT_LIKE[1] * PILOT_T * speed


@dataclass
class BitStream:
    bits: list
    margins: list
    starts: list
    glitches: list                    # (bit index, length in T) where the stream was broken
    end: float                        # sample time of the last edge used
    tail_pulses: int = 0              # data-like pulses left after the expected bits


def _tail(lengths: np.ndarray, k: int, speed: float) -> int:
    """Data-like pulses from index k up to the pause. A block read to its header's length
    should end there; more data after it means an edge was added somewhere (a slip), and
    the last real bits were cut off to make the length fit."""
    count = 0
    while k + count < len(lengths) and 0.3 * ZERO_T * speed < lengths[k + count] \
            < 1.6 * ONE_T * speed:
        count += 1
    return count


def read_bits(lengths: np.ndarray, starts: np.ndarray, speed: float, threshold: float,
              expected_bits: int | None) -> BitStream:
    """Pulse pairs -> bits. lengths/starts begin at the first data pulse.

    Without expected_bits (no header in front) the block ends at the first pulse that cannot
    be data, as on a Spectrum. With it, the reader keeps going through glitches until it has
    that many bits, a long silence or a new pilot, and records each glitch for repair.
    Glitch rules:
      * a single pulse of about 2 x 1710 T is a 1 bit whose middle edge was lost;
      * a longer pulse (a dropout) is recorded as a glitch and skipped.
    The halves of a bit are not compared with each other: an offset or baseline droop makes
    them unequal (600 + 1100 T for a 0 is common), and only their sum is reliable.
    """
    one = ONE_T * speed
    persist = expected_bits is not None
    out = BitStream([], [], [], [], float(starts[0]) if len(starts) else 0.0)

    def emit(pair_t, k):
        out.bits.append(1 if pair_t > threshold else 0)
        out.margins.append((pair_t - threshold) / threshold)
        out.starts.append(starts[k])

    k, n = 0, len(lengths)
    pilot_run = 0
    while k < n:
        if persist and len(out.bits) >= expected_bits:
            # the last bit's second half is followed by the pause: skip it, count the rest
            out.tail_pulses = _tail(lengths, k + 1, speed)
            break
        a = lengths[k]
        pilot_run = pilot_run + 1 if _pilot_like(a, speed) else 0
        if pilot_run > 32:                              # the next block's pilot
            break
        if a > 1.6 * one:
            if 1.6 * one < a < 2.6 * one and (k + 1 >= n or lengths[k + 1] < 1.6 * one):
                emit(a, k)                              # 1 bit, middle edge lost
                k += 1
                continue
            if not persist or a > 0.1 * CPU_HZ * speed:   # pause, or 100 ms of nothing
                break
            out.glitches.append((len(out.bits), float(a)))
            k += 1
            continue
        if k + 1 >= n:
            emit(2 * a, k)
            k += 1
            break
        pair = a + lengths[k + 1]
        if lengths[k + 1] > 1.6 * one and not (1.6 * one < lengths[k + 1] < 2.6 * one
                                               and persist):
            # The block's last bit: its second half runs into the pause (after the final
            # edge the level just decays), so it is decided from its first half.
            emit(2 * a, k)
            k += 1
            if not persist:
                break
            continue
        if pair < 0.45 * 2 * ZERO_T * speed and not persist:
            break                                       # noise
        emit(pair, k)
        k += 2
    out.end = float(starts[min(k, n - 1)]) if n else 0.0
    return out


# Transition kinds of the pulse aligner, and their extra costs (in units of squared
# normalised timing error, so 9 is a 3-sigma miss).
PAIR, LOST_EDGE_ONE, LOST_EDGE_ZERO, SPLIT, SKIP, LAST_HALF = range(6)
ALIGN_SIGMA = 0.15                     # relative timing spread of a pair sum
ALIGN_PENALTY = np.array([0.0, 6.0, 9.0, 6.0, 12.0, 0.0])


@njit(cache=True)
def _align(lengths, zero, one, sigma, penalty, has_pause):
    """Cheapest way to read pulses 0..n-1 as bits (a shortest path over pulse indices).

    From pulse k a bit can be read as
      PAIR            pulses k, k+1               (the normal case)
      LOST_EDGE_ONE   pulse k alone, ~2 x 1710 T   (a 1 whose middle edge was lost)
      LOST_EDGE_ZERO  pulse k alone, ~2 x 855 T    (a 0 whose middle edge was lost)
      SPLIT           pulses k, k+1, k+2           (an extra edge inside the bit)
    or pulse k can be skipped (SKIP). If the last pulse is the pause after the block,
    LAST_HALF reads the last bit from pulse n-2 alone. Each way costs the squared relative
    error of its length sum against the nearer of the two nominal bit lengths, plus a fixed
    penalty for anything but PAIR. Returns per-node predecessor, transition kind and bit.
    """
    n = lengths.shape[0]
    cost = np.full(n + 1, np.inf)
    prev = np.full(n + 1, -1, dtype=np.int64)
    kind = np.full(n + 1, -1, dtype=np.int64)
    bit = np.zeros(n + 1, dtype=np.int64)
    cost[0] = 0.0
    nominal0, nominal1 = 2.0 * zero, 2.0 * one
    for k in range(n):
        base = cost[k]
        if base == np.inf:
            continue
        options_sum = np.empty(4)
        options_to = np.empty(4, dtype=np.int64)
        options_kind = np.empty(4, dtype=np.int64)
        count = 0
        if k + 1 < n and not (has_pause and k + 1 == n - 1):
            options_sum[count] = lengths[k] + lengths[k + 1]
            options_to[count] = k + 2
            options_kind[count] = PAIR
            count += 1
        if k + 2 < n and not (has_pause and k + 2 >= n - 1):
            options_sum[count] = lengths[k] + lengths[k + 1] + lengths[k + 2]
            options_to[count] = k + 3
            options_kind[count] = SPLIT
            count += 1
        if not (has_pause and k == n - 1):
            options_sum[count] = lengths[k]
            options_to[count] = k + 1
            options_kind[count] = LOST_EDGE_ONE      # also tried as LOST_EDGE_ZERO below
            count += 1
        if has_pause and k == n - 2:
            options_sum[count] = 2.0 * lengths[k]
            options_to[count] = n
            options_kind[count] = LAST_HALF
            count += 1
        for i in range(count):
            total = options_sum[i]
            target = options_to[i]
            for b in range(2):
                nominal = nominal1 if b == 1 else nominal0
                this_kind = options_kind[i]
                if this_kind == LOST_EDGE_ONE:
                    this_kind = LOST_EDGE_ONE if b == 1 else LOST_EDGE_ZERO
                error = (total - nominal) / (sigma * nominal)
                c = base + error * error + penalty[this_kind]
                if c < cost[target]:
                    cost[target] = c
                    prev[target] = k
                    kind[target] = this_kind
                    bit[target] = b
        if not (has_pause and k == n - 1):
            c = base + penalty[SKIP]
            if c < cost[k + 1]:
                cost[k + 1] = c
                prev[k + 1] = k
                kind[k + 1] = SKIP
                bit[k + 1] = 0
    return prev, kind, bit, cost


def _block_extent(lengths: np.ndarray, speed: float, persist: bool) -> tuple[int, bool]:
    """Number of pulses that belong to the block, and whether the last of them is the pause.

    Without a known length the block ends, as on a Spectrum, at the first pulse that cannot
    be data. With one (persist) only a pause of 100 ms or more, or the next pilot, ends it,
    so a dropout is read through."""
    one, zero = ONE_T * speed, ZERO_T * speed
    limit = 0.1 * CPU_HZ * speed if persist else 2.6 * one
    pilot_run = 0
    for k, length in enumerate(lengths):
        pilot_run = pilot_run + 1 if _pilot_like(length, speed) else 0
        if pilot_run > 32:
            return k - pilot_run + 1, False
        if length > limit or (not persist and length < 0.25 * zero):
            return k + 1, length > limit
    return len(lengths), False


def align_bits(lengths: np.ndarray, starts: np.ndarray, speed: float, threshold: float,
               expected_bits: int | None) -> BitStream:
    """Pulses -> bits by the cheapest alignment (see _align); glitches are the transitions
    other than PAIR. With expected_bits, bits beyond it (noise after the block) are cut."""
    n, has_pause = _block_extent(lengths, speed, expected_bits is not None)
    out = BitStream([], [], [], [], float(starts[0]) if len(starts) else 0.0)
    if n < 2:
        return out
    prev, kind, bit, cost = _align(lengths[:n].astype(np.float64), ZERO_T * speed, ONE_T * speed,
                             ALIGN_SIGMA, ALIGN_PENALTY, has_pause)
    # With a pause, the block may end on the last data pulse (node n - 1) or read its last
    # bit from a lone first half (LAST_HALF into node n); take whichever path is cheaper.
    node = n
    if has_pause and cost[n - 1] < cost[n]:
        node = n - 1
    path = []
    while node > 0 and prev[node] >= 0:
        path.append((prev[node], node, kind[node], bit[node]))
        node = prev[node]
    path.reverse()
    for k, to, this_kind, b in path:
        if this_kind == SKIP:
            out.glitches.append((len(out.bits), float(lengths[k])))
            continue
        total = 2.0 * lengths[k] if this_kind == LAST_HALF else float(np.sum(lengths[k:to]))
        if this_kind not in (PAIR, LAST_HALF):
            out.glitches.append((len(out.bits), total))
        out.bits.append(int(b))
        out.margins.append((total - threshold) / threshold)
        out.starts.append(starts[k])
    if expected_bits is not None and len(out.bits) > expected_bits:
        first_extra = int(np.searchsorted(starts, out.starts[expected_bits]))
        out.tail_pulses = _tail(lengths, first_extra + 1, speed)
        del out.bits[expected_bits:], out.margins[expected_bits:], out.starts[expected_bits:]
        out.glitches = [g for g in out.glitches if g[0] < expected_bits]
    last = path[-1][1] if path else 0
    out.end = float(starts[min(last, len(starts) - 1)])
    if out.starts and expected_bits is not None and len(out.bits) == expected_bits:
        out.end = float(starts[min(np.searchsorted(starts, out.starts[-1]) + 2,
                                   len(starts) - 1)])
    return out


def _stream_ok(stream: BitStream, expected: int | None) -> bool:
    bits = np.array(stream.bits, dtype=np.uint8)
    whole = len(bits) // 8 * 8
    if whole < 16 or (expected is not None and len(bits) != expected):
        return False
    return int(np.bitwise_xor.reduce(np.packbits(bits[:whole]))) == 0


def _read(aligner, lengths, starts, speed, threshold, expected) -> BitStream:
    """"pairs": the ROM's pairing; "viterbi": the cheapest alignment; "auto": pairs, and
    if that block fails its parity (or comes out the wrong length), Viterbi; if both fail,
    the better aligned of the two."""
    if aligner == "pairs":
        return read_bits(lengths, starts, speed, threshold, expected)
    if aligner == "viterbi":
        return align_bits(lengths, starts, speed, threshold, expected)
    paired = read_bits(lengths, starts, speed, threshold, expected)
    if _stream_ok(paired, expected):
        return paired
    aligned = align_bits(lengths, starts, speed, threshold, expected)
    if _stream_ok(aligned, expected):
        return aligned
    # Neither passes: keep the one whose bits are better aligned. Pairs that straddle a bit
    # boundary (after a lost edge) sum to about 1710 + 855 T, right at the threshold.
    return aligned if _close_count(aligned) < _close_count(paired) else paired


def _close_count(stream: BitStream) -> int:
    return int(np.count_nonzero(np.abs(np.asarray(stream.margins)) < 0.15))


def _expected_bits(previous: "DecodedBlock | None") -> int | None:
    """A data block after a good standard header is (header length + 2) bytes long."""
    if previous is None:
        return None
    data = previous.data
    if len(data) == 19 and data[0] == 0 and previous.parity_ok:
        return 8 * (int.from_bytes(data[12:14], "little") + 2)
    return None


def decode_pulses(edges: np.ndarray, rate: int, min_pilot: int = 200,
                  speed_range=(0.8, 1.25), pilot_spread: float = 0.15,
                  threshold_scale: float = 1.0, persist: bool = True,
                  first_expected_len: int | None = None,
                  aligner: str = "auto") -> list[DecodedBlock]:
    """Turn edge times into standard-speed tape blocks, scanning the tape in order as the ROM
    does: a pilot is only looked for after the previous block has ended, so a long run of 1
    bits inside a block (about 1625 T per pulse) is never taken for a slow pilot.

    persist: when the block follows a good header, read through glitches up to the length the
    header gives (see read_bits). first_expected_len supplies that length for the first block
    when its header is not in the stretch being decoded. aligner: "pairs" (read_bits, the ROM's
    pairing), "viterbi" (align_bits) or "auto" (default: pairs, Viterbi if that fails)."""
    if len(edges) < 2:
        return []
    t_per_sample = CPU_HZ / rate
    lengths = np.diff(edges) * t_per_sample   # pulse lengths in T at nominal speed
    blocks, position = [], 0
    while True:
        run = _next_pilot(lengths, position, min_pilot, PILOT_T * speed_range[0],
                          PILOT_T * speed_range[1], pilot_spread)
        if run is None:
            break
        a, b = run
        position = b
        pilot_t = float(np.median(lengths[a:b]))
        speed = pilot_t / PILOT_T
        # Sync: the first pulse after the pilot that is clearly shorter than a pilot pulse.
        # Its partner follows; together they are about 0.65 of a pilot pulse.
        j = b
        while j < min(b + 4, len(lengths)) and lengths[j] > 0.75 * pilot_t:
            j += 1
        if j + 1 >= len(lengths):
            break
        sync_sum = lengths[j] + lengths[j + 1]
        if not (0.35 * pilot_t < sync_sum < 1.1 * pilot_t):
            continue
        first = j + 2                                  # index of the first data pulse
        threshold = BIT_THRESHOLD_T * speed * threshold_scale
        expected = _expected_bits(blocks[-1] if blocks else None) if persist else None
        if persist and not blocks and first_expected_len:
            expected = 8 * first_expected_len
        # Pulses up to the next pilot (or 2 x the longest standard block, if none), spikes merged
        # Inside a block the next pilot is judged at this block's speed: a 1 bit's half-pulse
        # is 1710 / 2168 = 0.79 of a pilot pulse, too close to a wide speed range.
        horizon = _next_pilot(lengths, first, min_pilot, PILOT_LIKE[0] * PILOT_T * speed,
                              PILOT_LIKE[1] * PILOT_T * speed, pilot_spread)
        stop = horizon[0] if horizon else len(lengths)
        pulse_lengths, pulse_starts = _merge_spikes(lengths[first:stop], edges[first:stop],
                                                    0.3 * ZERO_T * speed)
        stream = _read(aligner, pulse_lengths, pulse_starts, speed, threshold, expected)
        end_index = int(np.searchsorted(edges, stream.end))
        position = max(position, end_index)
        bits_array = np.array(stream.bits, dtype=np.uint8)
        whole = len(bits_array) // 8 * 8
        data = np.packbits(bits_array[:whole]).tobytes() if whole else b""
        if not data:
            continue
        blocks.append(DecodedBlock(
            data=data, start_sample=float(edges[a]), data_start_sample=float(edges[first]),
            end_sample=stream.end, speed=speed, pilot_pulses=b - a,
            pilot_edges=edges[a:b + 1].copy(), bit_edges=np.array(stream.starts + [stream.end]),
            bit_margin=np.array(stream.margins), bits=bits_array,
            glitches=stream.glitches, expected_len=None if expected is None else expected // 8,
            tail_pulses=stream.tail_pulses))
    return blocks


def decode_signal(signal: np.ndarray, rate: int, hysteresis: float = 0.15,
                  **kwargs) -> list[DecodedBlock]:
    return decode_pulses(find_edges(signal, rate, hysteresis), rate, **kwargs)
