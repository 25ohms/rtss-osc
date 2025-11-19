"""Resampling helpers."""
from __future__ import annotations

import numpy as np

try:
    import soxr
except ImportError:  # pragma: no cover - optional dependency
    soxr = None


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a numpy audio array to a target rate.

    Falls back to linear interpolation if high-quality resamplers are unavailable.
    """

    if orig_sr == target_sr:
        return audio

    if soxr is not None:
        return soxr.resample(audio, orig_sr, target_sr).astype(np.float32)

    ratio = target_sr / float(orig_sr)
    new_len = int(round(audio.shape[-1] * ratio))
    orig_idx = np.arange(audio.shape[-1])
    target_idx = np.linspace(0, audio.shape[-1] - 1, new_len)
    return np.interp(target_idx, orig_idx, audio).astype(np.float32)
