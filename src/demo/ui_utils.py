"""Utilities for computing and plotting spectrograms."""
from __future__ import annotations

import math
from typing import Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np


def compute_spectrogram(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (S_db, freqs, times) for plotting."""

    S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)) ** 2
    S_db = librosa.power_to_db(S, ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop_length)
    return S_db, freqs, times


def plot_spectrogram(
    S_db: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    ax,
    title: str = "",
) -> None:
    """Draw a spectrogram on the provided matplotlib Axes."""

    mesh = ax.pcolormesh(times, freqs, S_db, shading="auto", cmap="magma")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    if title:
        ax.set_title(title)
    existing = getattr(ax, "_spectrogram_colorbar", None)
    if existing is not None:
        existing.remove()
    ax._spectrogram_colorbar = ax.figure.colorbar(mesh, ax=ax, format="%+2.0f dB")


def create_stem_figure(num_stems: int = 4):
    """Return (fig, axes) for a grid of stem spectrograms."""

    cols = 2 if num_stems > 1 else 1
    rows = math.ceil(num_stems / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3 * rows), squeeze=False)
    flat_axes = axes.flatten()
    for extra_ax in flat_axes[num_stems:]:
        extra_ax.axis("off")
    return fig, flat_axes
