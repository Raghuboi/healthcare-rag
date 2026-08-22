"""No top-level data-path assumptions in production (Plan 011).

After the ``src/`` migration (Plan 002) production modules resolve corpus,
docs, and eval resources through ``settings``/``importlib.resources``; a
hard-coded ``data/`` or ``docs/`` path literal at module level would be a
stale checkout assumption.  The detector only inspects strings that execute
at import time.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.architecture._import_audit import (
    SRC,
    import_time_strings,
    looks_like_data_path,
)


def test_no_top_level_data_path_assumptions_in_production() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for text in import_time_strings(tree):
            if looks_like_data_path(text):
                violations.append(f"{path.relative_to(SRC)}: {text!r}")
    assert violations == [], "\n".join(violations)


def test_detector_flags_module_level_data_path(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text('DATA_PATH = "data/chunks_lipitor.json"\n')
    tree = ast.parse(module.read_text())
    assert any(looks_like_data_path(text) for text in import_time_strings(tree))


def test_detector_ignores_data_path_inside_functions(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text('def resolve():\n    return Path("data") / "x.json"\n')
    tree = ast.parse(module.read_text())
    assert not any(looks_like_data_path(text) for text in import_time_strings(tree))
