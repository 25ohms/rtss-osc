"""Audio streaming utilities."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Optional

import sounddevice as sd


def create_input_stream(
    callback: Callable,
    samplerate: int,
    blocksize: int,
    device: Optional[int | str] = None,
    channels: int = 2,
    dtype: str = "float32",
    **kwargs,
) -> sd.InputStream:
    """Return a configured sounddevice InputStream."""

    return sd.InputStream(
        device=device,
        samplerate=samplerate,
        blocksize=blocksize,
        channels=channels,
        dtype=dtype,
        callback=callback,
        **kwargs,
    )


@contextmanager
def input_stream(
    callback: Callable,
    samplerate: int,
    blocksize: int,
    device: Optional[int | str] = None,
    channels: int = 2,
    dtype: str = "float32",
    **kwargs,
):
    """Context manager for an input stream that ensures clean shutdown."""

    stream = create_input_stream(
        callback=callback,
        samplerate=samplerate,
        blocksize=blocksize,
        device=device,
        channels=channels,
        dtype=dtype,
        **kwargs,
    )
    try:
        stream.start()
        yield stream
    finally:
        stream.stop()
        stream.close()
