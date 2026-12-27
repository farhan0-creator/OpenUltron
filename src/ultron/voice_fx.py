"""Ultron voice post-processing: subtle downward pitch-shift + metallic high-pass/reverb."""

from __future__ import annotations

import os

import numpy as np


def fx_enabled() -> bool:
    return os.environ.get("ULTRON_VOICE_FX", "1").strip().lower() not in ("0", "false", "no")


def process_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply lightweight Ultron DSP (pitch down ~ -1.8 semitones + metallic comb/reverb)."""
    if not fx_enabled() or audio.size == 0:
        return audio.astype(np.float32)

    from scipy.signal import butter, lfilter

    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)

    # Slight downward pitch shift (~ -1.8 semitones) via fast linear resample
    semitones = float(os.environ.get("ULTRON_VOICE_PITCH_ST", "-1.8"))
    factor = 2.0 ** (semitones / 12.0)
    if abs(factor - 1.0) > 0.01 and len(x) > 16:
        idx = np.arange(0, len(x), factor)
        idx = idx[idx < len(x) - 1]
        shifted = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        # Preserve approximate length cleanly
        if len(shifted) > len(x):
            x = shifted[: len(x)]
        else:
            x = np.pad(shifted, (0, len(x) - len(shifted)))

    # Subtle metallic high-pass + short-delay comb reverb
    b, a = butter(2, 140 / (sr / 2), btype="highpass")
    hp = lfilter(b, a, x)
    delay = max(1, int(sr * 0.014))
    reverb = np.zeros_like(hp)
    if delay < len(hp):
        reverb[delay:] = hp[:-delay] * 0.24
    y = x * 0.85 + hp * 0.25 + reverb
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)
