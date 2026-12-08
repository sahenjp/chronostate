"""Memory retrieval evaluation harness."""

from pathlib import Path as _Path
import sys as _sys

# Source-tree convenience: dependencies may be installed into the repository's
# gitignored .deps directory so no global/system Python mutation is required.
_DEPS = _Path(__file__).resolve().parents[2] / ".deps"
if _DEPS.exists() and str(_DEPS) not in _sys.path:
    _sys.path.insert(0, str(_DEPS))

__version__ = "0.1.0"
