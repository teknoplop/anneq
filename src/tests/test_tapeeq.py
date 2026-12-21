"""Tape decoder (src/tapeeq): formats, slicer, equaliser and repair on synthetic tape audio.

uv run --extra test pytest -q src/tests/test_tapeeq.py
"""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tapeeq import tapefmt  # noqa: E402
from tapeeq.decode import decisions_of, equalise_and_slice, _pick  # noqa: E402
from tapeeq.equaliser import EqualiserConfig, local_line, square_from_edges  # noqa: E402
from tapeeq.repair import repair_block  # noqa: E402
from tapeeq.slicer import decode_signal  # noqa: E402
from tapeeq.synth import header, tape_channel, tape_signal, with_parity  # noqa: E402

RATE = 44100


def data_block(n: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    return with_parity(b"\xff" + rng.integers(0, 256, n, dtype=np.uint8).tobytes())


def test_tap_and_tzx_round_trip(tmp_path):
    blocks = [header("TEST", 64), data_block(64)]
    tapefmt.write_tap(tmp_path / "t.tap", blocks)
    tapefmt.write_tzx(tmp_path / "t.tzx", blocks, text="test")
    assert [b.data for b in tapefmt.read_tap(tmp_path / "t.tap")] == blocks
    assert [b.data for b in tapefmt.read_tzx(tmp_path / "t.tzx")] == blocks
    assert all(tapefmt.parity_ok(b) for b in blocks)
    assert tapefmt.describe(blocks[0]) == 'header Bytes "TEST" 64'


def test_slicer_reads_a_clean_tape_and_uses_the_header_length():
    blocks = [header("CLEAN", 300), data_block(300)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000)
    decoded = decode_signal(x, rate)
    assert [b.data for b in decoded] == blocks
    assert decoded[1].expected_len == 302


@pytest.mark.parametrize("speed", [0.92, 1.07])
def test_slicer_follows_tape_speed(speed):
    blocks = [header("SPEED", 100), data_block(100, seed=1)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000, speed=speed)
    decoded = decode_signal(x, rate)
    assert [b.data for b in decoded] == blocks
    assert decoded[0].speed == pytest.approx(speed, rel=0.01)


def test_a_run_of_one_bits_is_not_taken_for_a_pilot():
    # 400 bytes of 0xFF: 6400 pulses of 1710 T, 0.79 of a pilot pulse
    blocks = [header("ONES", 402), with_parity(b"\xff" + b"\xff" * 400 + b"\x00")]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000, speed=1.05)
    assert [b.data for b in decode_signal(x, rate)] == blocks


def test_slicer_survives_a_band_limited_tape():
    rng = np.random.default_rng(2)
    blocks = [header("TAPE", 400), data_block(400, seed=2)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000)
    y = tape_channel(x, rate, rng, hf_khz=4.0, lf_hz=30, snr_db=35)
    assert [b.data for b in decode_signal(y, rate)] == blocks


def test_local_line_is_exact_on_a_line_far_from_zero():
    # the running-sum version lost precision this far from zero (see equaliser.local_line)
    x = 1e7 + np.arange(5000) * 41.3
    t = 3.0 + 0.97 * x
    assert np.allclose(local_line(x, t, 32), t, atol=1e-6)


def test_square_from_edges_averages_over_each_sample():
    reference = np.r_[np.ones(10), -np.ones(10)]
    out = square_from_edges(20, np.array([9.25]), reference, 0, 20)
    assert out[9] == pytest.approx(0.5)            # 3/4 of sample 9 before the edge
    assert out[5] == 1.0 and out[15] == -1.0


def test_equaliser_recovers_a_block_the_slicer_loses():
    """A 3 ms dropout to -26 dB: the raw slicer loses the block, the equaliser reads it.
    (On synthetic dropouts the equaliser wins about as often as it loses; this seed is one
    it wins. The library results are the real comparison.)"""
    rng = np.random.default_rng(1)
    blocks = [header("EQ", 2000), data_block(2000, seed=5)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1500)
    y = tape_channel(x, rate, rng, hf_khz=3.0, lf_hz=40, droop=0.3, snr_db=32,
                     dropouts=[(3.57, 0.003, 0.05)])
    raw = decode_signal(y, rate)
    assert raw[0].data == blocks[0]
    data = raw[1]
    assert not data.parity_ok
    start = int(data.start_sample - 0.05 * rate)
    segment = y[start:]
    rel = _pick(decode_signal(segment, rate, first_expected_len=2002),
                data.start_sample - start, rate)
    eq = equalise_and_slice(segment, rate, rel.pilot_edges, rel, 2002, EqualiserConfig())
    assert eq is not None and eq.data == blocks[1]


def test_repair_flips_the_one_close_call():
    blocks = [header("REP", 200), data_block(200, seed=7)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000)
    decoded = decode_signal(x, rate)[1]
    bit = 8 * 57 + 3
    decoded.bits[bit] ^= 1                        # misread one bit ...
    decoded.bit_margin[bit] = -0.05 if decoded.bits[bit] == 0 else 0.05   # ... narrowly
    decoded.data = np.packbits(decoded.bits[: len(decoded.bits) // 8 * 8]).tobytes()
    assert not tapefmt.parity_ok(decoded.data)
    fixed, note = repair_block(decoded, 202)
    assert fixed == blocks[1], note


def test_decisions_of_marks_glitches_as_unknown():
    blocks = [header("GL", 100), data_block(100, seed=3)]
    x, rate = tape_signal(blocks, RATE, pilot_pulses=1000)
    block = decode_signal(x, rate)[1]
    block.glitches = [(400, 20000.0)]
    d = decisions_of(block, 0.0, rate)
    a, b = d.glitch_spans[0]
    assert a < block.bit_edges[400] < b
