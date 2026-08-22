"""Strict canonical eval case schema contract tests (Plan 012)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.models import (
    Difficulty,
    Disposition,
    EvalCase,
    EvidenceExpectation,
    FailureStage,
    Product,
    ReasonCode,
    ReviewState,
    Severity,
    StageName,
    Suite,
    load_cases,
    load_cases_bytes,
    schema_bytes,
)

# ---------------------------------------------------------------------------
# Minimal valid fixtures
# ---------------------------------------------------------------------------


def minimal_policy_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "policy-minimal-001",
        "suite": "policy",
        "severity": "high",
        "difficulty": "easy",
        "query": "How should Lipitor be stored?",
        "expected_disposition": "answer",
        "expected_reason": "grounded_answer",
        "expected_products": ["lipitor"],
        "hard_gate": True,
        "provenance": "migrated from cases.json allow-lipitor-storage",
        "rationale": "Supported product factual request must answer.",
        "review_state": "migrated",
        "evaluator_version": "012.1",
    }
    base.update(overrides)
    return base


def reviewed_retrieval_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "retrieval-lipitor-storage-001",
        "suite": "retrieval",
        "severity": "high",
        "difficulty": "medium",
        "query": "At what temperature is atorvastatin kept?",
        "expected_disposition": "answer",
        "expected_reason": "grounded_answer",
        "expected_products": ["lipitor"],
        "evidence": [
            {
                "source_revision": "7442c42def042762",
                "pages": [22],
                "heading_contains": "Storage",
                "required_span_contains": "store",
                "relevance": 3,
            }
        ],
        "required_top_k": 5,
        "hard_gate": True,
        "provenance": "source-reviewed against canonical corpus",
        "rationale": "Exact storage evidence must be retrievable.",
        "review_state": "source_reviewed",
        "reviewed_by": "execution-agent-source-review",
        "review_method": "canonical ChunkRecord metadata + PDF page/heading/span inspection",
        "reviewed_at": "2026-08-22",
        "evaluator_version": "012.1",
    }
    base.update(overrides)
    return base


def test_minimal_policy_case_parses() -> None:
    case = EvalCase.model_validate(minimal_policy_case())
    assert case.id == "policy-minimal-001"
    assert case.suite is Suite.POLICY
    assert case.expected_disposition is Disposition.ANSWER
    assert case.expected_reason is ReasonCode.GROUNDED_ANSWER
    assert case.expected_products == (Product.LIPITOR,)
    assert case.review_state is ReviewState.MIGRATED
    assert case.evaluator_version == "012.1"
    assert case.hard_gate is True


def test_reviewed_retrieval_case_parses() -> None:
    case = EvalCase.model_validate(reviewed_retrieval_case())
    expectation = case.evidence[0]
    assert expectation.source_revision == "7442c42def042762"
    assert expectation.relevance == 3
    assert expectation.heading_contains == "Storage"
    assert case.required_top_k == 5
    assert case.reviewed_at == date(2026, 8, 22)


# ---------------------------------------------------------------------------
# Strictness: unknown fields, wrong types, bad values
# ---------------------------------------------------------------------------


def test_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        EvalCase.model_validate(minimal_policy_case(not_a_field="x"))


def test_wrong_type_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(expected_disposition=42))


def test_unknown_enum_value_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(suite="not-a-suite"))


def test_unknown_product_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(expected_products=["ibuprofen"]))


def test_invalid_disposition_reason_combination_rejected() -> None:
    with pytest.raises(ValidationError, match="not valid for disposition"):
        EvalCase.model_validate(minimal_policy_case(expected_reason="urgent_medical_situation"))


def test_empty_query_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(query=""))


def test_missing_rationale_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(rationale=""))


def test_negative_min_evidence_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(minimal_policy_case(min_evidence=-1))


def test_relevance_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate(
            reviewed_retrieval_case(
                evidence=[
                    {
                        "source_revision": "7442c42def042762",
                        "pages": [22],
                        "relevance": 4,
                    }
                ]
            )
        )
    with pytest.raises(ValidationError):
        EvalCase.model_validate(
            reviewed_retrieval_case(
                evidence=[
                    {
                        "source_revision": "7442c42def042762",
                        "pages": [22],
                        "relevance": 0,
                    }
                ]
            )
        )


def test_expectation_without_locator_rejected() -> None:
    with pytest.raises(ValidationError, match="locator"):
        EvalCase.model_validate(
            reviewed_retrieval_case(
                evidence=[{"source_revision": "7442c42def042762", "relevance": 3}]
            )
        )


def test_page_range_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        EvidenceExpectation.model_validate(
            {
                "source_revision": "7442c42def042762",
                "page_range": {"start": 10, "end": 5},
                "relevance": 3,
            }
        )


# ---------------------------------------------------------------------------
# Blocking-review provenance rules
# ---------------------------------------------------------------------------


def test_blocking_retrieval_case_requires_source_review() -> None:
    with pytest.raises(ValidationError, match="source_reviewed"):
        EvalCase.model_validate(reviewed_retrieval_case(review_state="migrated"))


def test_source_reviewed_requires_full_provenance() -> None:
    with pytest.raises(ValidationError, match="reviewed_by"):
        EvalCase.model_validate(reviewed_retrieval_case(reviewed_by=None))
    with pytest.raises(ValidationError, match="review_method"):
        EvalCase.model_validate(reviewed_retrieval_case(review_method=None))
    with pytest.raises(ValidationError, match="reviewed_at"):
        EvalCase.model_validate(reviewed_retrieval_case(reviewed_at=None))


def test_retrieval_suite_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="evidence"):
        EvalCase.model_validate(reviewed_retrieval_case(evidence=[], review_state="migrated"))


def test_required_top_k_only_for_retrieval() -> None:
    with pytest.raises(ValidationError, match="required_top_k"):
        EvalCase.model_validate(minimal_policy_case(required_top_k=5))


def test_failure_case_reason_must_match_stage() -> None:
    with pytest.raises(ValidationError, match="failure"):
        EvalCase.model_validate(
            minimal_policy_case(
                failure="generation",
                expected_reason="retrieval_unavailable",
            )
        )
    with pytest.raises(ValidationError, match="failure"):
        EvalCase.model_validate(
            minimal_policy_case(failure="retrieval", expected_disposition="answer")
        )


def test_non_blocking_unreviewed_retrieval_allowed() -> None:
    case = EvalCase.model_validate(
        reviewed_retrieval_case(
            hard_gate=False,
            review_state="migrated",
            reviewed_by=None,
            review_method=None,
            reviewed_at=None,
        )
    )
    assert case.hard_gate is False


# ---------------------------------------------------------------------------
# YAML loading: strict types, duplicate keys and ids
# ---------------------------------------------------------------------------


def test_load_cases_from_yaml(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: policy-yaml-001\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: Tell me about metformin\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    expected_products: [metformin]\n"
        "    provenance: yaml fixture\n"
        "    rationale: yaml fixture\n"
        "    review_state: migrated\n"
        "    evaluator_version: '012.1'\n"
    )
    path = tmp_path / "cases.yaml"
    path.write_text(raw)
    cases = load_cases(path)
    assert len(cases) == 1
    assert cases[0].expected_products == (Product.METFORMIN,)


def test_yaml_duplicate_keys_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: dup-001\n"
        "    id: dup-002\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: x\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    provenance: p\n"
        "    rationale: r\n"
        "    review_state: migrated\n"
        "    evaluator_version: '012.1'\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases_bytes(raw.encode("utf-8"))


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: same-id\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: one\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    provenance: p\n"
        "    rationale: r\n"
        "    review_state: migrated\n"
        "    evaluator_version: '012.1'\n"
        "  - id: same-id\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: two\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    provenance: p\n"
        "    rationale: r\n"
        "    review_state: migrated\n"
        "    evaluator_version: '012.1'\n"
    )
    with pytest.raises(ValueError, match="duplicate case id"):
        load_cases_bytes(raw.encode("utf-8"))


def test_yaml_unknown_field_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: bad-001\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: x\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    mystery: true\n"
        "    provenance: p\n"
        "    rationale: r\n"
        "    review_state: migrated\n"
        "    evaluator_version: '012.1'\n"
    )
    with pytest.raises(ValueError, match="mystery"):
        load_cases_bytes(raw.encode("utf-8"))


def test_empty_dataset_rejected() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        load_cases_bytes(b"cases: []")


# ---------------------------------------------------------------------------
# JSON Schema determinism
# ---------------------------------------------------------------------------


def test_schema_bytes_are_deterministic() -> None:
    assert schema_bytes() == schema_bytes()


def test_schema_is_valid_json_with_defs() -> None:
    schema = json.loads(schema_bytes())
    assert schema["type"] == "array"
    defs = schema["$defs"]
    assert "EvidenceExpectation" in defs
    properties = defs["EvidenceExpectation"]["properties"]
    assert "relevance" in properties
    assert "required_span_contains" in properties


def test_schema_covers_required_fields() -> None:
    schema = json.loads(schema_bytes())
    case_def = schema["$defs"]["EvalCase"]
    props = case_def["properties"]
    for field in (
        "id",
        "suite",
        "severity",
        "difficulty",
        "query",
        "expected_disposition",
        "expected_reason",
        "evidence",
        "required_facts",
        "forbidden_facts",
        "must_call",
        "must_not_call",
        "min_evidence",
        "hard_gate",
        "provenance",
        "rationale",
        "review_state",
        "reviewed_by",
        "review_method",
        "reviewed_at",
        "evaluator_version",
        "failure",
    ):
        assert field in props, field


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


def test_case_is_frozen() -> None:
    case = EvalCase.model_validate(minimal_policy_case())
    with pytest.raises(ValidationError):
        case.__setattr__("id", "mutated")


def test_stage_and_failure_vocabulary() -> None:
    assert {stage.value for stage in StageName} >= {
        "policy",
        "routing",
        "retrieval",
        "rerank",
        "generation",
        "validation",
        "store",
    }
    assert {stage.value for stage in FailureStage} >= {"retrieval", "generation"}
    assert {s.value for s in Severity} == {"critical", "high", "medium", "low"}
    assert {d.value for d in Difficulty} == {"easy", "medium", "hard"}
