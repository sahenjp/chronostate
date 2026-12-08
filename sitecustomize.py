"""Project-local import bootstrap for reproducible source-tree runs.

Python imports sitecustomize automatically when this repository is the current
working directory.  Keeping this tiny shim here lets the exact verification
commands work without installing anything globally.
"""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
for rel in (".deps", "src"):
    path = str(_ROOT / rel)
    if path not in sys.path and (_ROOT / rel).exists():
        sys.path.insert(0, path)
