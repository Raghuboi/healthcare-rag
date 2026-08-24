"""Make the adapter package importable from the tests directory."""

from __future__ import annotations

import sys
from pathlib import Path

_ADAPTER_DIR = Path(__file__).resolve().parents[1]
if str(_ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_DIR))
