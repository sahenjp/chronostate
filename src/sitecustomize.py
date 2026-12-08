"""Source-tree dependency bootstrap for ``PYTHONPATH=src`` verification runs."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
_DEPS = str(_ROOT / ".deps")
if (_ROOT / ".deps").exists() and _DEPS not in sys.path:
    sys.path.insert(0, _DEPS)
