"""Chunking helpers for streaming audio."""
from __future__ import annotations

import numpy as np
from typing import Iterable


def iter_chunks(data: np.ndarray, block_size: int) -> Iterable[np.ndarray]:
    """Yield successive blocks from a 1D/2D numpy array."""

    if block_size <= 0:
        raise ValueError("block_size must be positive")

    total = data.shape[-1]
    for start in range(0, total, block_size):
        end = min(total, start + block_size)
        yield data[..., start:end]
