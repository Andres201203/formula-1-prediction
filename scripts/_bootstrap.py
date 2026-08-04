"""Put the project root and ``src/`` on the import path.

Imported for its side effect by every script in this directory so they can be
run directly (``python scripts/2_train.py``) from the repository root.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
