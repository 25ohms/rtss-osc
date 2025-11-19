"""Simple profiling helpers."""
from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def timed(label: str):
    """Context manager that prints elapsed time for a code block."""

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        print(f"{label} took {elapsed:.3f}s")
