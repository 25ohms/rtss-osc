"""Compatibility namespace for demo modules in src/."""
# Package init
from pathlib import Path
import pkgutil

__path__ = pkgutil.extend_path(__path__, __name__)
_SRC = Path(__file__).resolve().parent.parent / "src" / "demo"
if _SRC.exists():
    __path__.append(str(_SRC))
