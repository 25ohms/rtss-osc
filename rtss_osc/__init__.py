"""Compatibility namespace for the rtss_osc package in src/."""

from pathlib import Path
import pkgutil

__path__ = pkgutil.extend_path(__path__, __name__)
_SRC_PATH = Path(__file__).resolve().parent.parent / "src" / "rtss_osc"
if _SRC_PATH.exists():
    __path__.append(str(_SRC_PATH))

