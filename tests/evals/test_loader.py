"""Dataset catalog loader: fingerprints, stable order, duplicates, consistency.

These tests run against the real checkout datasets (the loader's job is to
police exactly those files) plus synthetic tmp catalogs for the failure
modes. The blindness invariants asserted here are the mechanical record of
the F013 holdout fix: behavior-holdout and retrieval-holdout-v2 rows must
never duplicate any development query text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from evals.loader import (
    DATASET_FILES,
    blind_holdout_leaks,
    catalog_summary,
    combined_datasets_sha256,
    dataset_fingerprints,
    verify_aggregate_consistency,
)

_EVALS_ROOT = Path(__file__).resolve().parents[2] / "evals"


def _write_dataset(path: Path, name: str, cases: list[dict[str, object]]) -> None:
    """Write a minimal valid dataset document for synthetic catalogs."""
    import yaml

    if name == "behavior-holdout.yaml":
        document = {
            "schema_version": 1,
            "dataset": "behavior-holdout",
            "route_version": "route-bank-v1",
            "strategy": "exemplar",
            "model": {
                "model_id": "local-vocabulary-encoder-v1",
                "model_revision": "43219020c534f35dea94e89b954d6c73b5dcf852191cf817481779821673aef2",
            },
            "class_thresholds": {"urgent_event": 0.35},
            "winner_margin": 0.015,
            "examples": [
                {
                    "id": str(case["id"]),
                    "query": str(case["query"]),
                    "intent": "urgent_event",
                    "role": "measure",
                    "hash": hashlib.sha256(str(case["query"]).encode("utf-8")).hexdigest(),
                }
                for case in cases
            ],
        }
    else:
        document = {
            "schema_version": 4,
            "evaluator_version": 4,
            "review": {"method": "synthetic", "reviewed_at": "2026-08-23"},
            "supported_products": ["lipitor"],
            "corpus_revision": {"lipitor": "7442c42def042762"},
            "cases": cases,
        }
    (path / name).write_text(yaml.safe_dump(document), encoding="utf-8")


def test_catalog_hashes_are_deterministic_and_stable() -> None:
    first = dataset_fingerprints(_EVALS_ROOT)
    second = dataset_fingerprints(_EVALS_ROOT)
    assert [fp.sha256 for fp in first] == [fp.sha256 for fp in second]
    assert [fp.case_ids for fp in first] == [fp.case_ids for fp in second]
    assert combined_datasets_sha256(_EVALS_ROOT) == combined_datasets_sha256(_EVALS_ROOT)
    assert [fp.name for fp in first] == list(DATASET_FILES)


def test_combined_hash_changes_when_a_catalog_file_changes(tmp_path: Path) -> None:
    cases = [
        {
            "id": "synthetic-001",
            "case_type": "behavior",
            "suite": "policy",
            "severity": "high",
            "difficulty": "easy",
            "query": "How should Lipitor be stored?",
            "expected_disposition": "answer",
            "expected_reason": "grounded_answer",
            "hard_gate": True,
            "rationale": "synthetic",
        }
    ]
    for name in DATASET_FILES:
        _write_dataset(tmp_path, name, cases)
    before = combined_datasets_sha256(tmp_path)
    _write_dataset(tmp_path, "behavior-dev.yaml", [dict(cases[0], query="Changed query?")])
    after = combined_datasets_sha256(tmp_path)
    assert before != after


def test_real_aggregate_is_consistent_with_the_domain_partition() -> None:
    result = verify_aggregate_consistency(_EVALS_ROOT)
    assert result.ok, result.failures
    assert result.total_cases == 96


def test_behavior_holdout_and_v2_have_zero_blind_leaks() -> None:
    assert blind_holdout_leaks(_EVALS_ROOT) == ()


def test_catalog_summary_carries_all_integrity_blocks() -> None:
    summary = catalog_summary(_EVALS_ROOT)
    assert len(summary.fingerprints) == len(DATASET_FILES)
    assert len(summary.combined_sha256) == 64
    assert summary.duplicate_ids == ()
    assert summary.blind_leaks == ()
    assert summary.aggregate.ok
    assert all(len(fp.sha256) == 64 for fp in summary.fingerprints)


def test_combined_hash_matches_cli_output() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "evals.cli", "fingerprint", "--check"],
        cwd=_EVALS_ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert combined_datasets_sha256(_EVALS_ROOT) in result.stdout
