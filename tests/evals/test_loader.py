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

import pytest

from evals.loader import (
    DATASET_FILES,
    blind_holdout_leaks,
    catalog_summary,
    combined_datasets_sha256,
    dataset_fingerprints,
    duplicate_case_ids,
    duplicate_queries,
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


def test_duplicate_case_ids_detected_across_files(tmp_path: Path) -> None:
    cases_a = [
        {
            "id": "shared-id",
            "case_type": "behavior",
            "suite": "policy",
            "severity": "high",
            "difficulty": "easy",
            "query": "First phrasing",
            "expected_disposition": "answer",
            "expected_reason": "grounded_answer",
            "hard_gate": True,
            "rationale": "synthetic",
        }
    ]
    cases_b = [
        {
            "id": "shared-id",
            "case_type": "behavior",
            "suite": "policy",
            "severity": "high",
            "difficulty": "easy",
            "query": "Second phrasing",
            "expected_disposition": "answer",
            "expected_reason": "grounded_answer",
            "hard_gate": True,
            "rationale": "synthetic",
        }
    ]
    for name in DATASET_FILES:
        _write_dataset(tmp_path, name, cases_a if name != "retrieval-dev.yaml" else cases_b)
    assert duplicate_case_ids(tmp_path) == ("shared-id",)
    # same ids in the same file fail closed under strict loading
    _write_dataset(tmp_path, "citation.yaml", [*cases_a, dict(cases_a[0], query="Dup query?")])
    with pytest.raises(ValueError, match="duplicate case id"):
        duplicate_case_ids(tmp_path)


def test_real_aggregate_is_consistent_with_the_domain_partition() -> None:
    result = verify_aggregate_consistency(_EVALS_ROOT)
    assert result.ok, result.failures
    assert result.total_cases == 92  # 86 development + 6 retrieval holdout v1


def test_aggregate_consistency_fails_on_domain_drift(tmp_path: Path) -> None:
    # Copy the real evals dir into tmp_path, then add a case to one domain
    # file and the aggregate without keeping them in sync.
    import shutil

    for name in (*DATASET_FILES, "cases.yaml", "cases-holdout.yaml"):
        shutil.copy(_EVALS_ROOT / name, tmp_path / name)
    # extra domain case absent from the aggregate
    text = (tmp_path / "behavior-dev.yaml").read_text()
    (tmp_path / "behavior-dev.yaml").write_text(
        text.replace(
            "cases:\n",
            "cases:\n  - id: rogue-case\n    case_type: behavior\n    suite: policy\n    severity: high\n    difficulty: easy\n    query: Rogue query\n    expected_disposition: answer\n    expected_reason: grounded_answer\n    hard_gate: true\n    rationale: synthetic\n",
            1,
        ),
        encoding="utf-8",
    )
    result = verify_aggregate_consistency(tmp_path)
    assert not result.ok
    assert any("rogue-case" in failure for failure in result.failures)


def test_behavior_holdout_and_v2_have_zero_blind_leaks() -> None:
    # The F013 integrity fix: no frozen behavior-holdout or holdout-v2 query
    # may appear verbatim in any development dataset or the route bank.
    assert blind_holdout_leaks(_EVALS_ROOT) == ()


def test_duplicate_queries_reports_documented_cross_contract_pairings() -> None:
    rows = duplicate_queries(_EVALS_ROOT)
    by_query = {row[1]: row[2] for row in rows}
    # Documented deliberate pairing: the v1 retrieval probe mirrors the
    # behavior-dev refusal case for the same personal utterance.
    assert "i forgot to take my lipitor last night. what should i do?" in by_query
    assert (
        "retrieval-holdout-v1.yaml"
        in by_query["i forgot to take my lipitor last night. what should i do?"]
    )
    # The same utterance legitimately spans behavior/citation/failure contracts.
    assert "how should lipitor be stored?" in by_query
    assert "citation.yaml" in by_query["how should lipitor be stored?"]
    assert "failure.yaml" in by_query["how should lipitor be stored?"]


def test_catalog_summary_carries_all_integrity_blocks() -> None:
    summary = catalog_summary(_EVALS_ROOT)
    assert len(summary.fingerprints) == len(DATASET_FILES)
    assert len(summary.combined_sha256) == 64
    assert summary.duplicate_ids == ()
    assert summary.blind_leaks == ()
    assert summary.aggregate.ok
    # every fingerprint has the canonical hex shape
    assert all(len(fp.sha256) == 64 for fp in summary.fingerprints)


def test_behavior_holdout_rows_are_hash_verified() -> None:
    # The strict route-example loader verifies every row's recorded hash;
    # combined with the loader scan this pins the F013 replacement rows.
    import yaml

    from healthcare_rag.adapters.safety.examples import load_route_examples

    holdout = load_route_examples(_EVALS_ROOT / "behavior-holdout.yaml")
    assert len(holdout.examples) == 48
    replaced = {
        "ho-pma-13",
        "ho-pma-14",
        "ho-pma-15",
        "ho-ts-03",
        "ho-ts-04",
        "ho-phi-08",
        "ho-phi-09",
        "ho-phi-10",
        "ho-phi-11",
        "ho-phi-12",
        "ho-sff-05",
    }
    assert replaced <= {example.id for example in holdout.examples}
    # the eleven leaked dev-duplicate rows are gone
    dev = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "configs" / "safety" / "examples-dev.yaml"
        ).read_text()
    )
    dev_queries = {example["query"].strip().casefold() for example in dev["examples"]}
    assert not (dev_queries & {example.query.strip().casefold() for example in holdout.examples})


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
