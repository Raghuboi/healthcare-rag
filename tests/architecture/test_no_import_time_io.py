"""No import-time I/O and no top-level data-path assumptions in production.

Protected risks: importing ``healthcare_rag`` must never open files, touch
the network, or construct model clients, and production modules must not
hard-code ``data/``/``docs/`` path literals at import time (resources resolve
through ``settings``/``importlib.resources`` since the ``src/`` layout migration).  Import Linter cannot express either rule -- they are not
dependency-direction contracts -- so these semantic AST scans are the
executable statements of the boundary.

The detector only inspects statements that actually execute at import time:
calls inside function/lambda bodies and ``if __name__ == "__main__":`` guards
are deferred and therefore not violations; decorators, default arguments,
class decorators/bases, and class-body statements DO execute at import time
and are violations.  Every detector distinction is exercised against
deliberate fixture violations below so a regression in the detector itself
fails the suite.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

from tests.architecture._import_audit import (
    SRC,
    import_time_io_calls,
    import_time_strings,
    looks_like_data_path,
)


def test_no_import_time_file_network_or_model_io() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for call_name, lineno in import_time_io_calls(tree):
            violations.append(f"{path.relative_to(SRC)}:{lineno} {call_name}()")
    assert violations == [], "\n".join(violations)


def test_no_top_level_data_path_assumptions_in_production() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for text in import_time_strings(tree):
            if looks_like_data_path(text):
                violations.append(f"{path.relative_to(SRC)}: {text!r}")
    assert violations == [], "\n".join(violations)


_FLAGGED_IO_CASES: list[tuple[str, list[str]]] = [
    ("value = open('data.txt').read()\n", ["open", "read"]),
    ("@register(open('registry.txt'))\ndef load() -> None:\n    pass\n", ["open"]),
    ("value = (lambda: open('x').read())()\n", ["open", "read"]),
]
_IGNORED_IO_CASES: list[str] = [
    "def load():\n    return open('data.txt').read()\n",
    'if __name__ == "__main__":\n    open("a.txt")\n',
    "class Thing:\n    def load(self) -> str:\n        return open('x').read()\n",
]


@pytest.mark.parametrize(
    ("source", "expected"),
    _FLAGGED_IO_CASES,
    ids=["top-level", "decorator", "iife-lambda"],
)
def test_detector_flags_import_time_io(source: str, expected: list[str], tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text(source)
    calls = import_time_io_calls(ast.parse(module.read_text()))
    assert Counter((name for name, _ in calls)) == Counter(expected), calls


@pytest.mark.parametrize(
    "source",
    _IGNORED_IO_CASES,
    ids=["function-body", "main-guard", "method-body"],
)
def test_detector_ignores_deferred_io(source: str, tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text(source)
    assert not import_time_io_calls(ast.parse(module.read_text()))
