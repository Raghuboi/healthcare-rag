"""Production code never imports the test or eval trees (Plan 011).

Import Linter enforces the same boundary with a forbidden contract; this AST
test makes the check executable inside the test suite itself and includes
TYPE_CHECKING-guarded imports, which Import Linter does not inspect.
"""

from __future__ import annotations

from pathlib import Path

from tests.architecture._import_audit import SRC, imported_modules

_FORBIDDEN_ROOTS = ("tests", "evals")


def _is_forbidden(module: str) -> bool:
    return any(module == root or module.startswith(f"{root}.") for root in _FORBIDDEN_ROOTS)


def test_production_never_imports_tests_or_evals() -> None:
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        for module in imported_modules(path):
            if _is_forbidden(module):
                offenders.append(f"{path.relative_to(SRC)}: imports {module}")
    assert offenders == [], "\n".join(offenders)


def test_detector_flags_a_tests_import_in_a_fixture(tmp_path: Path) -> None:
    module = tmp_path / "leak.py"
    module.write_text("from tests.support.fakes import FakeRetriever\n")
    assert _is_forbidden("tests.support.fakes")
    assert any(_is_forbidden(m) for m in imported_modules(module))


def test_detector_flags_an_evals_import_in_a_fixture(tmp_path: Path) -> None:
    module = tmp_path / "leak.py"
    module.write_text("import evals.cli\n")
    assert _is_forbidden("evals.cli")
    assert any(_is_forbidden(m) for m in imported_modules(module))
