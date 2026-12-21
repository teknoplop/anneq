"""Synthetic tape audio: the ROM's square wave for given blocks, through a simple tape channel.

Used by the tests, and handy for trying the decoder on a known answer:

    signal, rate = tape_signal([block1, block2], rate=44100)
    received = tape_channel(signal, rate, rng, hf_khz=3.0, lf_hz=40, droop=0.6, snr_db=30,
                            dropouts=[(1.5, 0.01, 0.1)])
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .slicer import CPU_HZ, ONE_T, PILOT_T, SYNC1_T, SYNC2_T, ZERO_T


def block_pulses(block: bytes, pilot_pulses: int | None = None) -> list[int]:
    """Half-pulse lengths in T for one standard-speed block, as SA-BYTES writes it."""
    if pilot_pulses is None:
        pilot_pulses = 8063 if block[:1] == b"\x00" else 3223
    pulses = [PILOT_T] * pilot_pulses + [SYNC1_T, SYNC2_T]
    for bit in np.unpackbits(np.frombuffer(block, np.uint8)):
        half = ONE_T if bit else ZERO_T
        pulses += [half, half]
    return pulses


def tape_signal(blocks: list[bytes], rate: int = 44100, pause_s: float = 0.5,
                pilot_pulses: int | None = None, speed: float = 1.0) -> tuple[np.ndarray, int]:
    """±1 square wave for the blocks, each followed by a pause at the last level. Edges fall
    between samples; each sample is the average level over its width."""
    edges, t = [], pause_s * CPU_HZ
    for block in blocks:
        for length in block_pulses(block, pilot_pulses):
            edges.append(t)
            t += length * speed
        edges.append(t)
        t += pause_s * CPU_HZ
    edges = np.array(edges) * rate / CPU_HZ              # in samples
    n = int(t * rate / CPU_HZ) + 1
    knots = np.concatenate([[-0.5], edges, [n - 0.5]])
    levels = np.where(np.arange(len(knots) - 1) % 2 == 0, -1.0, 1.0)
    integral = np.concatenate([[0.0], np.cumsum(levels * np.diff(knots))])
    centres = np.arange(n, dtype=np.float64)
    return (np.interp(centres + 0.5, knots, integral)
            - np.interp(centres - 0.5, knots, integral)), rate


def tape_channel(x: np.ndarray, rate: int, rng: np.random.Generator, hf_khz: float = 4.0,
                 lf_hz: float = 30.0, droop: float = 0.0, snr_db: float = 40.0,
                 dropouts=()) -> np.ndarray:
    """A crude tape: 2nd-order low-pass at hf_khz (head loss), 1st-order high-pass at lf_hz
    (AC coupling), `droop` of an extra 300 Hz high-pass mixed in (baseline wander on long
    pulses), dropouts as (start s, length s, gain) with the highs cut harder than the lows,
    and white noise at snr_db."""
    b, a = sps.butter(2, hf_khz * 1000, "low", fs=rate)
    y = sps.lfilter(b, a, x)
    b, a = sps.butter(1, lf_hz, "high", fs=rate)
    y = sps.lfilter(b, a, y)
    if droop:
        b, a = sps.butter(1, 300, "high", fs=rate)
        y = (1 - droop) * y + droop * sps.lfilter(b, a, y)
    for start, length, gain in dropouts:
        i0, i1 = int(start * rate), int((start + length) * rate)
        b, a = sps.butter(1, 1500, "low", fs=rate)
        y[i0:i1] = gain * sps.lfilter(b, a, y[i0:i1])
    power = np.mean(y ** 2)
    return y + rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(y))


def header(name: str, length: int, kind: int = 3, start: int = 32768) -> bytes:
    """A standard 19-byte header block (flag 0x00, type, 10-char name, length, param1, param2,
    parity)."""
    body = bytes([0x00, kind]) + name.encode("latin-1")[:10].ljust(10) + \
        length.to_bytes(2, "little") + start.to_bytes(2, "little") + (32768).to_bytes(2, "little")
    return with_parity(body)


def with_parity(body: bytes) -> bytes:
    parity = 0
    for byte in body:
        parity ^= byte
    return body + bytes([parity])
