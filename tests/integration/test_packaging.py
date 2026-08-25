"""Packaging and repository-owned evaluation layout contracts."""

from __future__ import annotations

from pathlib import Path

from tests.evaluation.runner import (
    CASES_ROOT,
    blind_holdout_leaks,
    development_dataset_bytes,
    load_dataset_bytes,
    load_development_dataset,
)


def test_eval_datasets_resolve_from_the_repo_owned_checkout() -> None:
    checkout = Path(__file__).resolve().parents[2] / "tests" / "evaluation" / "cases"
    assert checkout == CASES_ROOT
    assert (CASES_ROOT / "safety.yaml").is_file()
    assert (CASES_ROOT / "retrieval_holdout.yaml").is_file()
    assert (CASES_ROOT / "safety_holdout.yaml").is_file()
    assert load_development_dataset().cases
    assert development_dataset_bytes().startswith(b"schema_version: 4")
    cases = load_dataset_bytes((CASES_ROOT / "retrieval_holdout.yaml").read_bytes()).cases
    assert len(cases) == 37 and len({case.id for case in cases}) == 37
    assert all(case.suite.value == "retrieval_holdout" for case in cases)
    assert blind_holdout_leaks(CASES_ROOT) == ()
