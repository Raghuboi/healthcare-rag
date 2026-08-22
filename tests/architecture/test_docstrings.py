"""Executable production docstring policy tests."""

import subprocess
from pathlib import Path

from tests.support.paths import REPO_ROOT

_CHECKER = REPO_ROOT / "scripts" / "check_docstrings.py"


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "run", "python", str(_CHECKER), "--root", str(root)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_live_production_tree_passes() -> None:
    result = _run(REPO_ROOT / "src" / "healthcare_rag")
    assert result.returncode == 0, result.stdout + result.stderr


def test_checker_flags_missing_module_class_function_and_method(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(
        "class Missing:\n    def method(self):\n        return 1\n\ndef function():\n    return 2\n"
    )
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "module docstring" in result.stdout
    assert "class Missing" in result.stdout
    assert "callable Missing.method" in result.stdout
    assert "callable function" in result.stdout


def test_checker_allows_narrow_dunder_abstract_overload_and_property_exemptions(
    tmp_path: Path,
) -> None:
    (tmp_path / "valid.py").write_text(
        '"""A meaningful fixture module contract."""\n'
        "from abc import abstractmethod\n"
        "from typing import overload\n\n"
        "class Contract:\n"
        '    """A meaningful fixture class contract."""\n'
        "    def __repr__(self):\n"
        "        return 'Contract'\n\n"
        "    @property\n"
        "    def value(self):\n"
        "        return 1\n\n"
        "    @abstractmethod\n"
        "    def abstract(self): ...\n\n"
        "    @overload\n"
        "    def overloaded(self, value: int) -> int: ...\n"
    )
    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
