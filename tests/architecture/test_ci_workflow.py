"""High-signal CI workflow contract tests."""

import subprocess
from pathlib import Path

from tests.support.paths import REPO_ROOT

_CHECKER = REPO_ROOT / "scripts" / "lint_workflow.py"


def _run(workflow: Path, makefile: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "run", "python", str(_CHECKER), str(workflow), "--makefile", str(makefile)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_live_ci_is_thin_local_gate_mirror() -> None:
    result = _run(REPO_ROOT / ".github" / "workflows" / "ci.yml", REPO_ROOT / "Makefile")
    assert result.returncode == 0, result.stdout + result.stderr


def test_validator_rejects_model_groups_secrets_and_missing_cancellation(tmp_path: Path) -> None:
    workflow = tmp_path / "ci.yml"
    workflow.write_text(
        "name: CI\n"
        "on:\n  workflow_dispatch:\n"
        "permissions:\n  contents: read\n"
        "jobs:\n  check:\n    timeout-minutes: 15\n    steps:\n"
        "      - uses: actions/checkout@v4\n"
        "      - uses: astral-sh/setup-uv@v6\n"
        "      - run: uv python install 3.12\n"
        "      - run: uv sync --locked --all-groups\n"
        "      - run: make check\n"
        "      - run: echo ${{ secrets.TOKEN }}\n"
    )
    result = _run(workflow, REPO_ROOT / "Makefile")
    assert result.returncode == 1
    assert "concurrency cancellation is required" in result.stdout
    assert "--all-groups" in result.stdout
    assert "secrets." in result.stdout
    assert "missing required commands" in result.stdout
