"""``logging.basicConfig`` only in CLI/process setup (Plan 011).

The process boundary owns logging configuration; library modules must use
named loggers only.  ``cli/interactive.py`` is the interactive process entry
point and is the single allowed caller.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.architecture._import_audit import SRC

_ALLOWED_BASIC_CONFIG = {"cli/interactive.py"}


def _is_basic_config_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and call.func.attr == "basicConfig":
        return True
    return isinstance(call.func, ast.Name) and call.func.id == "basicConfig"


def find_basic_config_calls(root: Path, allowed: set[str]) -> list[tuple[str, int]]:
    offenders: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_basic_config_call(node):
                relative = str(path.relative_to(root))
                if relative not in allowed:
                    offenders.append((relative, node.lineno))
    return offenders


def test_logging_basic_config_only_in_cli_process_setup() -> None:
    assert find_basic_config_calls(SRC, _ALLOWED_BASIC_CONFIG) == []


def test_detector_flags_basic_config_outside_the_allowed_module(tmp_path: Path) -> None:
    module = tmp_path / "library_module.py"
    module.write_text("import logging\nlogging.basicConfig(level=logging.WARNING)\n")
    offenders = find_basic_config_calls(tmp_path, allowed=set())
    assert offenders == [("library_module.py", 2)]


def test_detector_accepts_basic_config_in_the_allowed_module(tmp_path: Path) -> None:
    module = tmp_path / "cli" / "interactive.py"
    module.parent.mkdir()
    module.write_text("import logging\nlogging.basicConfig(level=logging.WARNING)\n")
    assert find_basic_config_calls(tmp_path, _ALLOWED_BASIC_CONFIG) == []
