"""Adaptive equaliser front end for tape audio.

The tape channel between the Spectrum's EAR/MIC square wave and the recording: head gap and
azimuth error lose the high frequencies, the AC-coupled record and play chains lose the lows
(the baseline droops under long pulses), and dropouts (tape lifting off the head) cut the level
and the highs for a few milliseconds. The equaliser tries to undo that, so the slicer sees a
clean square wave again.

As in the anneq study, the equaliser is adaptive, trained on a known preamble, the pilot tone
in front of every block, then run decision-directed through the data. The candidates are the
two that did best on band-limited channels there, both RLS-trained:

* "rls": transversal equaliser. A window of received samples centred on the output sample
  (the slicer can wait, so the window looks ahead by half its width), plus a bias.
* "dfe": the same, plus feedback taps on past decisions, which is how magnetic-recording read
  channels cancel baseline wander. The signal is oversampled (10 or more samples per
  half-pulse), so each feedback tap is the average of the decided level over a bin of
  samples, not one sample: one previous sample nearly always equals the current one and
  would let the equaliser copy itself.

What the first attempts showed (see the README section):

1. The pilot alone is a poor training sequence. A square wave excites only 807 Hz and its odd
   harmonics, the data sit at 1023 and 2047 Hz, and with forgetting the RLS regularisation
   decays, so after a 2 to 5 s pilot the weights in the unexcited directions are arbitrary.
   The pilot is therefore learnt with lambda = 1, which keeps RLS exactly a ridge regression
   pulled towards the starting point (the identity equaliser); forgetting starts at the data.
2. One straight line through the pilot's edges is not an ideal reference: wow moves the phase
   by a quarter period over a pilot. Each ideal edge comes from a local fit instead.
3. Sample-by-sample decision direction (target sign(y)) is unstable on tape data: a run of 1
   bits sends nothing near 2 kHz for thousands of samples, P grows in those directions, and
   the next 0 bits come out as noise. The data target is instead regenerated from bit
   decisions: the slicer decides the bits (first pass: on the raw signal), the ideal square
   wave is rebuilt at nominal 855/1710 T timing with the tape speed tracked by a local fit,
   and the equaliser learns that. trace(P) is also capped (constant-trace RLS).

Targets are the ideal square wave through a Gaussian low-pass (`target_khz`): a sharp square
wave would ask for bandwidth the tape does not have, and RLS would boost hiss to try.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from .slicer import CPU_HZ, ONE_T, ZERO_T


@dataclass(frozen=True)
class EqualiserConfig:
    kind: str = "rls"                 # "rls" (transversal) or "dfe"
    window_ms: float = 0.25           # half-width of the feedforward window
    feedback_bins: int = 6            # DFE: number of decision-average feedback taps
    bin_ms: float = 0.25              # DFE: width of each bin
    forget: float = 0.999             # RLS forgetting factor in the data (pilot: 1)
    delta: float = 1.0                # P(0) = I / delta: large delta = strong regularisation
    trace_cap: float = 1.0            # cap trace(P) at this multiple of trace(P(0))
    target_khz: float = 5.0           # -3 dB point of the Gaussian low-pass on the target
    agc_ms: float = 2.0               # normalise by the RMS over this window first (0 = off)
    passes: int = 2                   # decision-aided passes through the data
    hysteresis: float = 0.15          # slicer hysteresis on the equalised output

    def label(self) -> str:
        parts = [self.kind, f"w{self.window_ms:g}", f"lam{self.forget:g}",
                 f"t{self.target_khz:g}k"]
        if self.kind == "dfe":
            parts.append(f"fb{self.feedback_bins}x{self.bin_ms:g}")
        parts.append(f"agc{self.agc_ms:g}" if self.agc_ms else "noagc")
        parts.append(f"p{self.passes}")
        parts.append(f"h{self.hysteresis:g}")
        return "-".join(parts)

    def with_(self, **changes) -> "EqualiserConfig":
        return replace(self, **changes)


@njit(cache=True)
def _local_line(x, t, half_span, w):
    n = x.shape[0]
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half_span), min(n, i + half_span + 1)
        sw = sx = st = sxx = sxt = 0.0
        for j in range(lo, hi):
            if w[j] == 0.0:
                continue
            dx, dt = x[j] - x[i], t[j] - t[i]       # centred on point i: no large numbers
            sw += w[j]
            sx += w[j] * dx
            st += w[j] * dt
            sxx += w[j] * dx * dx
            sxt += w[j] * dx * dt
        if sw == 0.0:
            out[i] = t[i]
            continue
        det = sw * sxx - sx * sx
        if det > 1e-12 * sw * sxx and det > 0.0:
            slope = (sw * sxt - sx * st) / det
            intercept = (st - slope * sx) / sw
        else:
            intercept = st / sw
        out[i] = t[i] + intercept
    return out


def local_line(x: np.ndarray, t: np.ndarray, half_span: int, weights=None) -> np.ndarray:
    """Value at each x[i] of a straight line fitted to (x, t) over i - half_span ..
    i + half_span (weighted least squares; weight 0 drops a point). The sums are taken about
    point i itself: running sums over a whole block lose precision (x^2 summed over 400 000
    bits reaches 1e19), which once put the late edges of a long block 8 samples out."""
    w = np.ones(len(x)) if weights is None else weights.astype(np.float64)
    return _local_line(np.asarray(x, np.float64), np.asarray(t, np.float64), int(half_span), w)


def smooth_pilot_edges(edges: np.ndarray, half_span: int = 16) -> np.ndarray:
    """Ideal pilot edge times: each edge replaced by a local straight-line fit through the
    edges around it, after dropping edges more than a quarter of a half-period off a first
    fit (a click or a dropout)."""
    k = np.arange(len(edges), dtype=np.float64)
    half_period = float(np.median(np.diff(edges)))
    smoothed = local_line(k, edges, half_span)
    good = np.abs(edges - smoothed) < 0.25 * half_period
    return local_line(k, edges, half_span, good)


def ideal_data_edges(bit_starts: np.ndarray, bits: np.ndarray, speed: float, rate: int,
                     half_span: int = 32) -> np.ndarray:
    """Ideal edge times for decided bits: two per bit, at nominal 855/1710 T timing, with
    speed and phase following a local fit of the measured bit starts against nominal time.
    Bits whose measured start is far off the fit (a glitch) do not pull the fit."""
    n_bits = min(len(bits), len(bit_starts))
    bits, bit_starts = bits[:n_bits], bit_starts[:n_bits]
    samples_per_t = rate * speed / CPU_HZ
    half = np.where(bits > 0, ONE_T, ZERO_T) * samples_per_t        # nominal half-pulses
    nominal = np.concatenate([[0.0], np.cumsum(2 * half)])[:n_bits]
    first = local_line(nominal, bit_starts, half_span)
    good = np.abs(bit_starts - first) < 0.3 * ZERO_T * samples_per_t
    fitted = local_line(nominal, bit_starts, half_span, good)
    stretch = np.gradient(fitted) / np.maximum(np.gradient(nominal), 1e-9) if n_bits > 1 \
        else np.ones(n_bits)
    edges = np.empty(2 * n_bits)
    edges[0::2] = fitted
    edges[1::2] = fitted + stretch * half
    return edges


def gaussian_lowpass(rate: int, cutoff_hz: float) -> np.ndarray:
    """Unit-gain Gaussian FIR, -3 dB at cutoff_hz; no overshoot, so no ringing on edges."""
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * cutoff_hz) * rate     # in samples
    half = max(1, int(np.ceil(3 * sigma)))
    taps = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    return taps / taps.sum()


def square_from_edges(n_samples: int, edges: np.ndarray, reference: np.ndarray,
                      lo: int, hi: int) -> np.ndarray:
    """Ideal square wave on samples [lo, hi) switching at `edges` (fractional sample times).

    Each interval between edges takes the sign of the mean of `reference` over it, so a lost
    or extra edge cannot invert everything after it. Each sample is the average level over
    its width [n - 0.5, n + 0.5], exactly, from the running integral of the level.
    Samples outside [lo, hi) are NaN."""
    out = np.full(n_samples, np.nan)
    if hi - lo < 2:
        return out
    edges = np.sort(edges[(edges > lo) & (edges < hi - 1)])
    knots = np.concatenate([[lo - 0.5], edges, [hi - 0.5]])
    levels = np.empty(len(knots) - 1)
    for i in range(len(levels)):
        ia = int(np.ceil(knots[i]))
        ib = max(ia, int(np.floor(knots[i + 1])))
        levels[i] = 1.0 if np.mean(reference[ia: ib + 1]) >= 0 else -1.0
    integral = np.concatenate([[0.0], np.cumsum(levels * np.diff(knots))])
    centres = np.arange(lo, hi, dtype=np.float64)
    out[lo:hi] = np.interp(centres + 0.5, knots, integral) - np.interp(centres - 0.5, knots,
                                                                        integral)
    return out


@njit(cache=True)
def _regressor(x, feedback_levels, n, half_window, n_bins, bin_len, use_feedback, u):
    n_ff = 2 * half_window + 1
    for j in range(n_ff):
        m = n + half_window - j
        u[j] = x[m] if 0 <= m < x.shape[0] else 0.0
    u[n_ff] = 1.0
    for b in range(n_bins):
        total = 0.0
        if use_feedback:
            for k in range(bin_len):
                m = n - 1 - b * bin_len - k
                if m >= 0:
                    level = feedback_levels[m]
                    if not np.isnan(level):
                        total += level
        u[n_ff + 1 + b] = total / bin_len


@njit(cache=True)
def _rls_update(w, P, u, error, forget, Pu, gain, max_trace):
    """One RLS step. P's trace is then capped at max_trace (constant-trace RLS): with
    forgetting, directions the signal stops exciting grow P without limit, and tape data do
    stop exciting them; during a run of 1 bits nothing near 2 kHz is sent."""
    n_w = w.shape[0]
    for i in range(n_w):
        acc = 0.0
        for j in range(n_w):
            acc += P[i, j] * u[j]
        Pu[i] = acc
    denominator = forget
    for i in range(n_w):
        denominator += u[i] * Pu[i]
    for i in range(n_w):
        gain[i] = Pu[i] / denominator
        w[i] += gain[i] * error
    trace = 0.0
    for i in range(n_w):
        for j in range(i, n_w):
            value = (P[i, j] - gain[i] * Pu[j]) / forget
            P[i, j] = value
            P[j, i] = value
        trace += P[i, i]
    if trace > max_trace:
        scale = max_trace / trace
        for i in range(n_w):
            for j in range(n_w):
                P[i, j] *= scale


@njit(cache=True)
def _run_equaliser(x, target, feedback_levels, pilot_end, half_window, n_bins, bin_len,
                   forget, delta, trace_cap):
    """RLS (n_bins = 0) or RLS-DFE over x; returns the output y.

    Adapts towards target[n] wherever it is not NaN. Before pilot_end the forgetting factor is
    1 and the feedback inputs are held at 0 (the pilot is periodic, so its own past would
    predict it); from pilot_end on, the factor is `forget` and the feedback taps see the
    averaged decided levels before n.
    """
    n_ff = 2 * half_window + 1
    n_w = n_ff + 1 + n_bins
    w = np.zeros(n_w)
    w[half_window] = 1.0                              # start as the identity (centre tap)
    P = np.eye(n_w) / delta
    max_trace = trace_cap * n_w / delta
    u = np.zeros(n_w)
    Pu = np.zeros(n_w)
    gain = np.zeros(n_w)
    y = np.zeros(x.shape[0])
    for n in range(x.shape[0]):
        in_pilot = n < pilot_end
        _regressor(x, feedback_levels, n, half_window, n_bins, bin_len, not in_pilot, u)
        out = 0.0
        for j in range(n_w):
            out += w[j] * u[j]
        y[n] = out
        wanted = target[n]
        if not np.isnan(wanted):
            _rls_update(w, P, u, wanted - out, 1.0 if in_pilot else forget, Pu, gain,
                        max_trace)
    return y


def agc(x: np.ndarray, rate: int, window_ms: float) -> np.ndarray:
    if not window_ms:
        return x / (np.sqrt(np.mean(x * x)) + 1e-12)
    window = max(3, int(rate * window_ms / 1000))
    rms = np.sqrt(np.convolve(x * x, np.ones(window) / window, mode="same"))
    floor = 0.05 * np.median(rms)
    return x / np.maximum(rms, floor)


@dataclass
class Decisions:
    """Bit decisions for one block, in samples relative to the segment being equalised."""
    bit_starts: np.ndarray            # sample time of each bit's first edge
    bits: np.ndarray
    end: float                        # last data edge
    speed: float
    glitch_spans: list                # (start, stop) sample ranges not to learn from


def build_target(n_samples: int, rate: int, pilot_edges: np.ndarray,
                 decisions: Decisions | None, reference: np.ndarray, target_khz: float
                 ) -> tuple[np.ndarray, int]:
    """Training target over the segment (NaN where nothing is known) and the sample where
    the pilot part ends."""
    lowpass = gaussian_lowpass(rate, target_khz * 1000)
    ideal_pilot = smooth_pilot_edges(pilot_edges)
    half_period = float(np.median(np.diff(ideal_pilot)))
    trim = int(4 * half_period)                        # leave the ragged pilot ends out
    lo, hi = int(ideal_pilot[0]) + trim, int(ideal_pilot[-1]) - trim
    square = square_from_edges(n_samples, ideal_pilot, reference, lo, hi)
    if decisions is not None and len(decisions.bits) > 16:
        edges = ideal_data_edges(decisions.bit_starts, decisions.bits, decisions.speed, rate)
        d_lo = int(np.ceil(decisions.bit_starts[0]))
        d_hi = min(n_samples, int(decisions.end))
        data_square = square_from_edges(n_samples, edges, reference, d_lo, d_hi)
        for a, b in decisions.glitch_spans:
            data_square[max(0, int(a)): min(n_samples, int(b) + 1)] = np.nan
        fill = ~np.isnan(data_square)
        square[fill] = data_square[fill]
    # Low-pass the known parts; samples whose filter window reaches unknown ones stay NaN.
    known = ~np.isnan(square)
    smoothed = np.convolve(np.where(known, square, 0.0), lowpass, mode="same")
    coverage = np.convolve(known.astype(float), lowpass, mode="same")
    target = np.where(coverage > 0.999, smoothed, np.nan)
    return target, hi


def equalise(x: np.ndarray, rate: int, pilot_edges: np.ndarray, cfg: EqualiserConfig,
             decisions: Decisions | None) -> np.ndarray:
    """One equaliser pass over one block's stretch of signal. x starts a little before the
    pilot; pilot_edges (and decisions) are in samples relative to x. Without decisions it is
    trained on the pilot only and runs on with the weights it had at the pilot's end."""
    xn = agc(x - np.median(x), rate, cfg.agc_ms)
    target, pilot_end = build_target(len(xn), rate, pilot_edges, decisions, xn, cfg.target_khz)
    half_window = max(1, int(round(rate * cfg.window_ms / 1000)))
    n_bins = cfg.feedback_bins if cfg.kind == "dfe" else 0
    bin_len = max(1, int(round(rate * cfg.bin_ms / 1000)))
    feedback_levels = np.sign(target)                 # decided levels (NaN where unknown)
    return _run_equaliser(xn, target, feedback_levels, pilot_end, half_window, n_bins,
                          bin_len, cfg.forget, cfg.delta, cfg.trace_cap)
