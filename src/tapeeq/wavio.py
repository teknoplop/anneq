"""Reading tape recordings: any PCM WAV (8-bit unsigned, 16/24/32-bit, float), mono or stereo."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def read_wav(path: Path, channel: str = "mix") -> tuple[np.ndarray, int]:
    """Return (samples as float64 scaled to about ±1, sample rate).

    channel: "left", "right" or "mix" (mean of both) for stereo files; ignored for mono.
    """
    rate, raw = wavfile.read(str(path))
    if raw.dtype == np.uint8:
        samples = (raw.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(raw.dtype, np.integer):
        samples = raw.astype(np.float64) / float(np.iinfo(raw.dtype).max)
    else:
        samples = raw.astype(np.float64)
    if samples.ndim == 2:
        if channel == "left":
            samples = samples[:, 0]
        elif channel == "right":
            samples = samples[:, 1]
        else:
            samples = samples.mean(axis=1)
    return samples, int(rate)
