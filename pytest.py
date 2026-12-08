"""Source-tree shim for ``python3 -m pytest`` without global installation.

Dependencies are intentionally local to this repository under ``.deps/`` and
are gitignored.  The real pytest package is imported after putting ``.deps`` at
the front of ``sys.path``.
"""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
# ``python -m pytest`` puts this source tree ahead of site-packages, so the
# plain import below would resolve back to this shim.  Remove the tree root
# before importing the real dependency; local vendored paths remain first.
sys.path = [
    entry for entry in sys.path
    if Path(entry or ".").resolve() != root
]
for rel in (".deps", "src"):
    path = str(root / rel)
    if (root / rel).exists() and path not in sys.path:
        sys.path.insert(0, path)

import pytest as _real_pytest

raise SystemExit(_real_pytest.main())
