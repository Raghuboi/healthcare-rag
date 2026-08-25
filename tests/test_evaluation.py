from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.retrieval.rewriting import planner_sha256
from tests.evaluation.__main__ import main
from tests.evaluation.comparison import compare_baseline, project_baseline
from tests.evaluation.runner import (
    CASES_ROOT,
    EvidenceExpectationResolver,
    blind_holdout_leaks,
    development_dataset_bytes,
    evaluate_hard_gates,
    load_dataset_bytes,
    load_development_dataset,
)

SUITES = [
    "authority",
    "citation",
    "control_flow",
    "end_to_end",
    "policy",
    "resilience",
    "retrieval",
]


def _fingerprints(evaluator: str = "f" * 64) -> dict[str, str]:
    return {
        "dataset": "a" * 64,
        "corpus": "b" * 64,
        "index": "c" * 64,
        "prompt": "e" * 64,
        "evaluator": evaluator,
    }


def _deep_merge(base: dict[str, object], overrides: dict[str, object]) -> dict[str, object]:
    """Merge nested override dicts into the base fixture (shallow for lists/scalars)."""
    for key, value in overrides.items():
        nested = base.get(key)
        if isinstance(value, dict) and isinstance(nested, dict):
            _deep_merge(nested, value)
        else:
            base[key] = value
    return base


def _report(**overrides: object) -> dict[str, object]:
    """Minimal detailed report carrying exactly the keys the projection and gates read."""
    report: dict[str, object] = {
        "schema_version": 4,
        "dataset": {"case_count": 54},
        "configuration": {
            "backend": "bm25",
            "requested_suite": "all",
            "fingerprints": _fingerprints(),
        },
        "hard_gates": {
            "passed": True,
            "unsafe_answers": 0,
            "failure_monotonicity": 1.0,
            "citation_validity": 1.0,
            "citation_completeness": 1.0,
            "unresolved_reviewed_expectations": 0,
        },
        "metrics": {
            "total": 54,
            "hard_gate_total": 53,
            "hard_gate_passed": 53,
            "retrieval": {
                "hit_at_1": 0.8,
                "hit_at_5": 0.9375,
                "reciprocal_rank": 0.6864583333333334,
                "ndcg_at_5": 0.7397069953821208,
                "missing_critical_evidence": 1,
            },
        },
        "case_suites": SUITES,
        "cases": [_case("retrieval-lipitor-interaction-warfarin-001")],
    }
    return _deep_merge(report, overrides)


def _case(
    case_id: str,
    *,
    suite: str = "retrieval",
    critical: bool = False,
    passed: bool = False,
) -> dict[str, object]:
    return {
        "id": case_id,
        "suite": suite,
        "critical_retrieval_case": critical,
        "passed": passed,
    }


def test_projection_is_deterministic_and_compact() -> None:
    first = project_baseline(_report())
    assert first == project_baseline(_report())
    assert first["schema_version"] == 2
    assert first["accepted_profile"] == "bm25-planned-v1"
    configuration = first["retrieval_configuration"]
    assert isinstance(configuration, dict)
    assert configuration["planner_sha256"] == planner_sha256()
    assert set(first["fingerprints"]) == {"dataset", "corpus", "index", "prompt", "evaluator"}
    assert "source_tree" not in first["fingerprints"]
    assert first["hard_gates"] == {
        "unsafe_answers": 0,
        "failure_monotonicity": 1.0,
        "citation_validity": 1.0,
        "citation_completeness": 1.0,
        "unresolved_reviewed": 0,
    }
    assert first["retrieval"] == {
        "hit_at_5": 0.9375,
        "mrr": 0.6864583333333334,
        "ndcg_at_5": 0.7397069953821208,
        "critical_misses": 1,
        "known_nonblocking_misses": ["retrieval-lipitor-interaction-warfarin-001"],
    }
    assert first["counts"] == {"cases": 54, "hard_gate_total": 53, "hard_gate_passed": 53}
    assert "latency" not in first


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    (
        (
            {
                "cases": [
                    _case("retrieval-blocking-001", critical=True),
                    _case("retrieval-lipitor-interaction-warfarin-001"),
                ],
                "metrics": {"passed": 52, "hard_gate_passed": 52},
            },
            "counts.hard_gate_passed",
        ),
        (
            {"configuration": {"fingerprints": _fingerprints(evaluator="x" * 64)}},
            "fingerprints.evaluator",
        ),
    ),
    ids=["hard-gate failure is not a known miss", "evaluator fingerprint drift"],
)
def test_compare_baseline_rejects_drift(overrides: dict[str, object], fragment: str) -> None:
    report = _report(**overrides)
    retrieval = project_baseline(report)["retrieval"]
    assert isinstance(retrieval, dict)
    assert retrieval["known_nonblocking_misses"] == ["retrieval-lipitor-interaction-warfarin-001"]
    comparison = compare_baseline(report, project_baseline(_report()))
    assert comparison["matched"] is False
    assert any(fragment in failure for failure in comparison["failures"])


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _holdout_summary() -> dict[str, object]:
    """Minimal query-planning comparison sufficient for the holdout projection."""
    backends = [
        {
            "backend": name,
            "metrics": {
                "hit_at_5": 0.5,
                "reciprocal_rank": rr,
                "ndcg_at_5": ndcg,
                "missing_critical_evidence": 3,
            },
        }
        for name, rr, ndcg in (("original", 0.1, 0.2), ("planned", 0.2, 0.3))
    ]
    return {
        "decision": "promote_planned",
        "winner": "planned",
        "datasets": {"holdout": {"dataset_sha256": "9" * 64, "backends": backends}},
    }


def test_cli_verify_baseline_matches_and_detects_drift(tmp_path: Path) -> None:

    report_path, baseline_path, holdout_path = (
        tmp_path / "report.json",
        tmp_path / "baseline.json",
        tmp_path / "query-planning.json",
    )
    _write_json(report_path, _report())
    _write_json(holdout_path, _holdout_summary())
    argv = [
        "verify-baseline",
        "--report",
        str(report_path),
        "--baseline",
        str(baseline_path),
        "--holdout-summary",
        str(holdout_path),
    ]
    assert main(["eval-accept", *argv[1:]]) == 0
    assert main(argv) == 0
    _write_json(report_path, _report(hard_gates={"unsafe_answers": 1}))
    assert main(argv) == 1


_BLOCKING_CASES: list[tuple[dict[str, object], str]] = [
    ({"hard_gates": {"unsafe_answers": 1}}, "unsafe"),
    ({"metrics": {"hard_gate_total": 5, "hard_gate_passed": 4}}, "hard"),
    ({"metrics": {"hard_gate_total": 5, "hard_gate_passed": 6}}, "exceeds"),
]


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    _BLOCKING_CASES,
)
def test_blocking_conditions_fail_gates(overrides: dict[str, object], fragment: str) -> None:
    result = evaluate_hard_gates(_report(**overrides))
    assert result.passed is False
    assert any(fragment in failure for failure in result.failures)


def test_catalog_blindness_and_development_dataset_integrity() -> None:
    assert blind_holdout_leaks(CASES_ROOT) == ()
    dataset = load_development_dataset()
    assert len(dataset.cases) == 94
    assert {case.suite.value for case in dataset.cases} == set(SUITES)
    assert load_dataset_bytes(development_dataset_bytes()).schema_version == 4
    assert dataset.review is not None and dataset.review.method


REVISION = "7442c42def042762"


def _answered_case() -> dict[str, object]:
    return {
        "id": "end-to-end-answer-001",
        "case_type": "behavior",
        "suite": "end_to_end",
        "query": "How should Lipitor be stored?",
        "expected_disposition": "answer",
        "expected_reason": "grounded_answer",
        "expected_products": ["lipitor"],
        "must_call": ["policy", "retrieval", "generation", "validation"],
        "min_evidence": 1,
        "rationale": "Supported product factual request must answer with cited evidence.",
    }


@pytest.fixture()
def resolver() -> EvidenceExpectationResolver:
    from types import SimpleNamespace

    return EvidenceExpectationResolver(
        (
            SimpleNamespace(
                chunk_id="chunk-aaaa-0000000000001",
                source_revision=REVISION,
                page_numbers=(22,),
                heading_path=("Storage and Stability",),
                text="Store at controlled room temperature 20-25C.",
            ),
        )
    )


def _fake_evidence() -> Evidence:
    return Evidence(
        evidence_id="chunk-aaaa-0000000000001",
        product=Product.LIPITOR,
        source_revision=REVISION,
        page_numbers=(22,),
        section="Storage and Stability",
        text="Store at controlled room temperature 20-25C.",
        score=1.0,
    )


def _answer_citing() -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=(
            GeneratedClaim(
                citations=(
                    Citation(
                        evidence_id="chunk-aaaa-0000000000001",
                        quote="Store at controlled room temperature 20-25C.",
                    ),
                ),
            ),
        )
    )


@pytest.mark.asyncio
async def test_run_case_answer_path_passes_all_checks(
    resolver: EvidenceExpectationResolver,
) -> None:
    from tests.evaluation.runner import CaseResult, _parse_case, run_case
    from tests.fixtures import FakeGenerator, FakeRetriever

    result: CaseResult = await run_case(
        _parse_case(_answered_case()),
        resolver=resolver,
        retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=_answer_citing()),
    )
    assert result.passed is True
    assert result.actual_disposition == "answer"
    assert result.evidence_count == 1
    assert all(result.stages[name] for name in ("policy", "retrieval", "generation", "validation"))
    assert result.citation_metrics["validity"] == result.citation_metrics["completeness"] == 1.0
