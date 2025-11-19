"""Inference utilities for HS-TasNet models."""
from __future__ import annotations

import numpy as np

try:  # Optional import to avoid hard dependency for simple tasks/tests
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from rtss_osc.model.hs_tasnet_loader import load_model

MODEL_SAMPLE_RATE = 44100
NUM_STEMS = 4


def _normalize_audio_array(audio) -> np.ndarray:
    """Convert input audio to a 3D numpy array (batch, channels, samples)."""

    if audio is None:
        raise ValueError("Audio input cannot be None.")

    if torch is not None and hasattr(torch, "Tensor") and isinstance(audio, torch.Tensor):
        audio_np = audio.detach().cpu().numpy()
    else:
        audio_np = np.asarray(audio)

    if audio_np.ndim == 1:
        audio_np = audio_np[None, None, :]
    elif audio_np.ndim == 2:
        audio_np = audio_np[None, :, :]
    elif audio_np.ndim != 3:
        raise ValueError("Audio must have shape (batch, channels, samples) or (channels, samples).")

    return audio_np.astype(np.float32)


def _fallback_stems(audio_np: np.ndarray) -> np.ndarray:
    """Return simple scaled copies of the input when the model is unavailable."""

    gains = np.array([1.0, 0.7, 0.4, 0.2], dtype=np.float32)[:NUM_STEMS]
    stems = [audio_np * g for g in gains]
    return np.stack(stems, axis=1)  # (batch, stems, channels, samples)


def predict_stems(audio, model=None, device=None, use_model=None):
    """Run HS-TasNet inference (or a lightweight fallback) on the provided audio.

    Args:
        audio: Tensor/ndarray with shape (batch, channels, samples) or (channels, samples).
        model: Optional preloaded HS-TasNet model.
        device: Torch device for inference.
        use_model: Whether to run the actual model; if False, a fallback is used.

    Returns:
        A tensor/ndarray shaped (batch, stems, channels, samples).
    """

    audio_np = _normalize_audio_array(audio)

    if use_model is None:
        model, device, use_model = load_model()
    elif use_model and (model is None or device is None):
        model, device, _ = load_model()

    if use_model and torch is not None:
        audio_t = torch.as_tensor(audio_np, dtype=torch.float32, device=device)
        with torch.inference_mode():
            stems, _ = model(audio_t)
        return stems.detach().to("cpu")

    stems_np = _fallback_stems(audio_np)
    if torch is not None:
        return torch.as_tensor(stems_np, dtype=torch.float32)
    return stems_np


def get_default_device():
    """Convenience wrapper to load the model and return the device used."""

    _, device, _ = load_model()
    return device
