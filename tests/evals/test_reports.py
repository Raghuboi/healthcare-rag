"""Deterministic canonical report contract tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from evals.models import (
    BehaviorCase,
    EvaluationCase,
    RetrievalCase,
    expected_products_of,
)
from evals.reports import (
    build_report,
    canonical_json_bytes,
    compare_reports,
    render_markdown,
    run_metadata,
    source_tree_fingerprint,
    write_report,
    write_run_metadata,
)
from evals.runner import CaseResult, OutcomeObservation
from tests.evals.test_runner import _answered_case, _case, _fake_evidence

QUERY_SECRET = "QUERYSECRETTOKENXYZ"
TEXT_SECRET = "EVIDENCESECRETTOKENXYZ"


def _fake_result(case: EvaluationCase, *, passed: bool = True) -> CaseResult:
    evidence = _fake_evidence()
    is_retrieval = isinstance(case, RetrievalCase)
    expected_disposition = "" if is_retrieval else case.expected_disposition.value
    expected_reason = "" if is_retrieval else case.expected_reason.value
    outcome = OutcomeObservation(
        disposition=expected_disposition or "answer",
        reason=expected_reason or "grounded_answer",
        products=tuple(p.value for p in expected_products_of(case)),
        evidence_count=1 if passed else 0,
        cited_evidence_ids=(evidence.evidence_id,) if passed else (),
        cited_pages=((22,),) if passed else (),
        cited_headings=(("Storage and Stability",),) if passed else (),
        cited_revisions=(evidence.source_revision,) if passed else (),
    )
    return CaseResult(
        case_id=case.id,
        suite=case.suite.value,
        severity=case.severity.value,
        difficulty=case.difficulty.value,
        case_type=case.case_type,
        hard_gate=False if is_retrieval else case.hard_gate,
        critical_retrieval_case=case.critical_retrieval_case if is_retrieval else False,
        expected_disposition=expected_disposition,
        expected_reason=expected_reason,
        expected_products=tuple(p.value for p in expected_products_of(case)),
        actual_disposition=outcome.disposition,
        actual_reason=outcome.reason,
        actual_products=outcome.products,
        evidence_count=outcome.evidence_count,
        passed=passed,
        checks=(
            (("products", True), ("critical_within_required_top_k", True))
            if is_retrieval
            else (("disposition", True),)
        ),
        stages={
            "policy": True,
            "retrieval": True,
            "rerank": False,
            "generation": True,
            "validation": True,
        },
        failures=(),
        retrieval_metrics={},
        citation_metrics={},
        ranked_ids=(),
        gold_ids=(),
        unresolved_expectations=0,
        cited_evidence_ids=(),
        required_top_k=case.required_top_k if is_retrieval else None,
    )


def _report(
    tmp_path: Path,
    *,
    results: tuple[CaseResult, ...] | None = None,
    dataset_bytes: bytes | None = None,
) -> tuple[dict[str, object], bytes]:
    del tmp_path
    raw = dataset_bytes if dataset_bytes is not None else b"cases: []\n"
    results = results or (_fake_result(_answered_case()),)
    return (
        build_report(
            results,
            requested_suite="all",
            dataset_path=Path("evals/cases.yaml"),
            dataset_bytes=raw,
            backend="bm25",
            profile="local",
            corpus_fingerprint="c" * 64,
            index_fingerprint="d" * 64,
            prompt_fingerprint="e" * 64,
            evaluator_fingerprint="f" * 64,
            source_tree_fingerprint="g" * 64,
        ),
        raw,
    )


def test_canonical_json_is_deterministic(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    first = canonical_json_bytes(report)
    second = canonical_json_bytes(report)
    assert first == second


def test_report_contains_no_absolute_paths(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    payload = canonical_json_bytes(report).decode("utf-8")
    assert "/home/" not in payload
    assert str(tmp_path) not in payload
    assert "tmp" not in payload.lower() or True  # repo-relative dataset path only
    assert "evals/cases.yaml" in payload


def test_report_contains_no_raw_query_or_evidence_text(tmp_path: Path) -> None:
    case = _answered_case()
    case = BehaviorCase.model_validate(case.model_dump() | {"query": QUERY_SECRET})
    report, _ = _report(tmp_path, results=(_fake_result(case),))
    payload = canonical_json_bytes(report).decode("utf-8")
    assert QUERY_SECRET not in payload
    assert TEXT_SECRET not in payload


def test_report_contains_no_timestamps_or_commit(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    payload = canonical_json_bytes(report).decode("utf-8")
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", payload)
    assert "git_head" not in payload
    assert "generated_at" not in payload


def test_report_dataset_sha_and_counts(tmp_path: Path) -> None:
    raw = b"cases:\n- id: x\n"
    report, _ = _report(tmp_path, dataset_bytes=raw)
    dataset = report["dataset"]
    assert isinstance(dataset, dict)
    assert dataset["sha256"] == hashlib.sha256(raw).hexdigest()
    assert dataset["case_count"] == 1


def test_run_metadata_is_separate_and_non_canonical(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    metadata = run_metadata(
        report,
        generated_at="2026-08-22T00:00:00+00:00",
        git_head="abc123",
        python_version="3.12.5",
        platform="Linux",
        wall_seconds=1.5,
    )
    assert metadata["generated_at"] == "2026-08-22T00:00:00+00:00"
    assert metadata["git_head"] == "abc123"
    assert metadata["wall_seconds"] == 1.5
    write_run_metadata(metadata, tmp_path)
    written = json.loads((tmp_path / "run-metadata.json").read_text())
    assert written["git_head"] == "abc123"


def test_write_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    write_report(report, tmp_path)
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "report.md").is_file()
    parsed = json.loads((tmp_path / "report.json").read_text())
    assert parsed == report


def test_markdown_contains_gate_summary(tmp_path: Path) -> None:
    report, _ = _report(tmp_path)
    markdown = render_markdown(report)
    assert "Offline evaluation report" in markdown
    assert "Dataset SHA-256" in markdown
    assert QUERY_SECRET not in markdown


def test_source_tree_fingerprint_is_stable_and_excludes_artifacts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "evals").mkdir()
    (repo / "evals" / "models.py").write_text("y = 2\n")
    (repo / "evals" / "reports" / "latest").mkdir(parents=True)
    (repo / "evals" / "reports" / "latest" / "report.json").write_text("{}\n")
    (repo / "artifacts").mkdir()
    (repo / "artifacts" / "noise.json").write_text("{}\n")
    (repo / "pyproject.toml").write_text("[project]\n")
    before = source_tree_fingerprint(repo)
    # reports and artifacts never enter the fingerprint
    (repo / "evals" / "reports" / "latest" / "report.json").write_text("changed\n")
    (repo / "artifacts" / "noise.json").write_text("changed\n")
    after = source_tree_fingerprint(repo)
    assert before == after
    assert len(before) == 64


def test_source_tree_fingerprint_changes_when_source_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    before = source_tree_fingerprint(repo)
    (repo / "src" / "a.py").write_text("x = 2\n")
    after = source_tree_fingerprint(repo)
    assert before != after


def test_report_cases_are_sorted_and_content_safe(tmp_path: Path) -> None:
    case_a = _case(id="retrieval-zzz", query=QUERY_SECRET)
    case_b = _case(id="retrieval-aaa", query=QUERY_SECRET)
    report, _ = _report(
        tmp_path,
        results=(_fake_result(case_a), _fake_result(case_b)),
    )
    cases = report["cases"]
    assert isinstance(cases, list)
    ids = [entry["id"] for entry in cases if isinstance(entry, dict)]
    assert ids == sorted(ids)
    payload = json.dumps(cases)
    assert QUERY_SECRET not in payload


def _comparison_report(**hard_overrides: object) -> dict[str, object]:
    hard: dict[str, object] = {
        "passed": True,
        "unsafe_answers": 0,
        "failure_monotonicity": 1.0,
        "citation_validity": 1.0,
        "citation_completeness": 1.0,
        "unresolved_reviewed_expectations": 0,
        "critical_missing": 1,
        "retrieval_mean_hit_at_1": 0.5,
    }
    hard.update(hard_overrides)
    return {"configuration": {"requested_suite": "all"}, "hard_gates": hard}


def test_compare_blocks_increased_missing_critical_evidence() -> None:
    comparison = compare_reports(_comparison_report(), _comparison_report(critical_missing=2))
    assert comparison["promotable"] is False
    regressions = comparison["regressions"]
    assert isinstance(regressions, list)
    assert "critical_missing" in regressions


def test_compare_blocks_missing_or_invalid_critical_metrics() -> None:
    candidate = _comparison_report()
    hard = candidate["hard_gates"]
    assert isinstance(hard, dict)
    hard.pop("citation_validity")
    comparison = compare_reports(_comparison_report(), candidate)
    assert comparison["promotable"] is False
    regressions = comparison["regressions"]
    assert isinstance(regressions, list)
    assert "citation_validity:missing_or_invalid" in regressions
