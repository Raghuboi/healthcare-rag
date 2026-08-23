"""Mutation probes: prove the slimmed suite still catches dangerous changes.

Each probe copies the production tree (``src/``) and the evaluator tree
(``evals/``) into a temporary directory, applies ONE mutation to the COPY,
and asserts that a targeted pytest run against the mutated copy FAILS while
the same targeted run passes against the unmutated copy.  Mutations are
applied to the copy only; the working tree and the installed package are
never modified.

The five protected change classes:

1. urgent precedence   -- disabling the urgent safety rule must not turn an
   emergency into a refusal/clarify/answer;
2. exact citation      -- accepting any quote must not pass validation;
3. retrieval ranking   -- flipping the RRF ordering must not survive;
4. baseline drift      -- making baseline comparison always "match" must not
   survive;
5. fail-closed errors  -- converting a retrieval failure into an answer
   attempt must not survive.

Each mutation is a single, plausibly-accidental source edit.  A probe fails
(loudly) when the snippet no longer matches the source exactly once, so a
refactor that moves the protected line breaks the probe instead of silently
weakening it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"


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
        if not key.startswith("COV_") and not key.startswith("COVERAGE_")
    }
    env["PYTHONPATH"] = os.pathsep.join((str(tree / "src"), str(tree), str(REPO_ROOT)))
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
            *[str(REPO_ROOT / target) for target in targets],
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
        relative_path="src/healthcare_rag/safety/rules.py",
        original=("        pattern=re.compile(_URGENT_PATTERN, re.IGNORECASE),\n"),
        mutated=(
            '        pattern=re.compile(r"\\b(?:zzz-urgent-rule-disabled)\\b", re.IGNORECASE),\n'
        ),
        targets=("tests/unit/safety/test_safety_precedence.py",),
    ),
    Mutation(
        label="exact-citation-support",
        relative_path="src/healthcare_rag/validation/citations.py",
        original="            if normalized_quote not in normalize_span(item.text):\n",
        mutated="            if False:  # accept any quote\n",
        targets=("tests/unit/validation/test_citations.py",),
    ),
    Mutation(
        label="retrieval-ranking",
        relative_path="src/healthcare_rag/retrieval/fusion.py",
        original="    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))\n",
        mutated="    ordered = sorted(scores.items(), key=lambda pair: (pair[1], pair[0]))\n",
        targets=("tests/unit/retrieval/test_fusion.py",),
    ),
    Mutation(
        label="baseline-drift",
        relative_path="evals/reports.py",
        original='    return {"matched": not failures, "failures": failures}\n',
        mutated='    return {"matched": True, "failures": failures}\n',
        targets=("tests/evals/test_baseline.py",),
    ),
    Mutation(
        label="fail-closed-errors",
        relative_path="src/healthcare_rag/application/service.py",
        original=(
            "        except (CorpusUnavailable, RetrievalUnavailable) as error:\n"
            '            self._log_degradation(request, "retrieval", error)\n'
            "            response = self._abstain(request, error.reason_code)\n"
        ),
        mutated=(
            "        except (CorpusUnavailable, RetrievalUnavailable) as error:\n"
            '            self._log_degradation(request, "retrieval", error)\n'
            "            response = await self._generate_and_validate(request, ())\n"
        ),
        targets=("tests/unit/application/test_service_typed_errors.py",),
    ),
)


@pytest.mark.parametrize("mutation", MUTATIONS, ids=[m.label for m in MUTATIONS])
def test_mutation_is_caught_by_targeted_suite(tmp_path: Path, mutation: Mutation) -> None:
    tree = tmp_path / "tree"
    # self-contained copy: src (mutated package), evals (mutated evaluator),
    # the corpus root the settings checkout fallback resolves (corpus/),
    # the safety route bank the composite policy loads (configs/), and
    # the eval datasets (evals/cases*.yaml)
    shutil.copytree(REPO_ROOT / "src", tree / "src")
    shutil.copytree(REPO_ROOT / "evals", tree / "evals")
    shutil.copytree(REPO_ROOT / "corpus", tree / "corpus")
    shutil.copytree(REPO_ROOT / "configs", tree / "configs")

    control = _run_targeted(tree, mutation.targets)
    assert control.returncode == 0, (
        f"control run failed for {mutation.label} (harness wiring is broken):\n"
        f"{control.stdout}\n{control.stderr}"
    )

    _apply_mutation(tree, mutation)
    mutated = _run_targeted(tree, mutation.targets)
    assert mutated.returncode != 0, (
        f"mutation {mutation.label!r} was NOT caught by {mutation.targets}"
    )
    assert re.search(r"\d+ failed", mutated.stdout), (
        f"mutation {mutation.label!r} failed for the wrong reason (collection error?):\n"
        f"{mutated.stdout}\n{mutated.stderr}"
    )
