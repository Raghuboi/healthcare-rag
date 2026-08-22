"""Import Linter contracts are executable from the test suite (Plan 011).

The canonical gate is ``uv run lint-imports`` (Makefile ``lint``/``check``).
This module re-runs it and proves the contract mechanism fails on a
deliberate fixture violation, so a regression that silently weakens the
configuration cannot hide behind a green production tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.support.paths import REPO_ROOT


def _lint_imports(cwd: Path, config: Path | None = None, env: dict[str, str] | None = None):
    command = [str(Path(sys.prefix) / "bin" / "lint-imports")]
    if config is not None:
        command.extend(["--config", str(config)])
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_lint_imports_passes_on_the_production_tree() -> None:
    result = _lint_imports(REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 broken" in result.stdout


def test_import_linter_fails_on_a_deliberate_violation(tmp_path: Path) -> None:
    # A mini package whose `app` layer illegally imports the `core` layer,
    # guarded by the same forbidden-contract shape used in .importlinter.
    core = tmp_path / "core"
    app = tmp_path / "app"
    core.mkdir()
    app.mkdir()
    (core / "__init__.py").write_text("")
    (app / "__init__.py").write_text("")
    (app / "evil.py").write_text("import core\n")
    (tmp_path / ".importlinter").write_text(
        "[importlinter]\n"
        "root_packages =\n"
        "    core\n"
        "    app\n"
        "\n"
        "[importlinter:contract:no-core-in-app]\n"
        "name = App never imports core\n"
        "type = forbidden\n"
        "source_modules =\n"
        "    app\n"
        "forbidden_modules =\n"
        "    core\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    result = _lint_imports(tmp_path, config=tmp_path / ".importlinter", env=env)
    assert result.returncode != 0, "deliberate violation passed Import Linter"
    assert "BROKEN" in result.stdout, result.stdout + result.stderr
