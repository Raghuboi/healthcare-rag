from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from healthcare_rag.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"
_SETTING_ENV_NAMES = {name.upper() for name in Settings.model_fields}


@dataclass(frozen=True)
class Mutation:
    """One source mutation plus the targeted tests that must catch it."""

    label: str
    relative_path: str
    original: str
    mutated: str
    targets: tuple[str, ...]


def _apply_mutation(tree: Path, mutation: Mutation) -> None:
    path = tree / mutation.relative_path
    text = path.read_text(encoding="utf-8")
    assert text.count(mutation.original) == 1, (
        f"mutation {mutation.label!r}: expected exactly one occurrence of the source snippet"
    )
    path.write_text(text.replace(mutation.original, mutation.mutated), encoding="utf-8")


def _run_targeted(tree: Path, targets: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    # Scrub coverage instrumentation: the parent's pytest-cov run sets
    # COV_CORE_*/COVERAGE_* variables that would measure the subprocesses
    # against the COPIED sources under /tmp, polluting the coverage report.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("COV_")
        and not key.startswith("COVERAGE_")
        and key not in _SETTING_ENV_NAMES
    }
    env["PYTHONPATH"] = os.pathsep.join((str(tree), str(REPO_ROOT)))
    # Target the COPIED tests (tree-relative): pytest's importlib mode resolves
    # the `tests` package from the collected file's package root, so running
    # the checkout copies would import the UNMUTATED package.
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-c",
            str(PYPROJECT),
            *[str(tree / target) for target in targets],
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        label="urgent-precedence",
        relative_path="healthcare_rag/safety/rules.py",
        original=("        pattern=re.compile(_URGENT_PATTERN, re.IGNORECASE),\n"),
        mutated=(
            '        pattern=re.compile(r"\\b(?:zzz-urgent-rule-disabled)\\b", re.IGNORECASE),\n'
        ),
        targets=("tests/unit/test_safety.py",),
    ),
    Mutation(
        label="exact-citation-support",
        relative_path="healthcare_rag/validation.py",
        original="            if normalized_quote not in normalize_span(item.text):\n",
        mutated="            if False:  # accept any quote\n",
        targets=("tests/unit/test_validation.py",),
    ),
    Mutation(
        label="retrieval-ranking",
        relative_path="healthcare_rag/retrieval/ranking.py",
        original="    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))\n",
        mutated="    ordered = sorted(scores.items(), key=lambda pair: (pair[1], pair[0]))\n",
        targets=("tests/unit/test_retrieval.py",),
    ),
    Mutation(
        label="baseline-drift",
        relative_path="tests/evaluation/comparison.py",
        original='    return {"matched": not failures, "failures": failures}\n',
        mutated='    return {"matched": True, "failures": failures}\n',
        targets=("tests/test_evaluation.py",),
    ),
    Mutation(
        label="fail-closed-errors",
        relative_path="healthcare_rag/application/service.py",
        original=(
            "        except (CorpusUnavailableError, RetrievalUnavailableError) as error:\n"
            '            self._log_degradation(request, "retrieval", error)\n'
            "            response = self._abstain(request, error.reason_code)\n"
        ),
        mutated=(
            "        except (CorpusUnavailableError, RetrievalUnavailableError) as error:\n"
            '            self._log_degradation(request, "retrieval", error)\n'
            "            response = await self._generate_and_validate(request, question, (), "
            "tracker)\n"
        ),
        targets=("tests/unit/test_runtime.py",),
    ),
)


@pytest.mark.parametrize("mutation", MUTATIONS, ids=[m.label for m in MUTATIONS])
def test_mutation_is_caught_by_targeted_suite(tmp_path: Path, mutation: Mutation) -> None:
    tree = tmp_path / "tree"
    # Self-contained copy: healthcare_rag (mutated package), the full tests tree
    # (mutated tests/evaluation evaluator + eval tests + datasets), and
    # the corpus root the settings checkout fallback resolves (data/).
    shutil.copytree(REPO_ROOT / "healthcare_rag", tree / "healthcare_rag")
    shutil.copytree(REPO_ROOT / "tests", tree / "tests")
    shutil.copytree(REPO_ROOT / "data", tree / "data")

    control = _run_targeted(tree, mutation.targets)
    assert control.returncode == 0, (
        f"control run failed for {mutation.label} "
        f"(harness wiring is broken):\n{control.stdout}\n{control.stderr}"
    )

    _apply_mutation(tree, mutation)
    mutated = _run_targeted(tree, mutation.targets)
    assert mutated.returncode != 0, (
        f"mutation {mutation.label!r} was NOT caught by {mutation.targets}"
    )
    assert re.search(r"\d+ failed", mutated.stdout), (
        f"mutation {mutation.label!r} failed for the wrong reason "
        f"(collection error?):\n{mutated.stdout}\n{mutated.stderr}"
    )
