"""Strict canonical eval dataset schema contract tests."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.models import (
    BehaviorCase,
    CitationCase,
    Disposition,
    EvalDataset,
    EvidenceExpectation,
    FailureCase,
    Product,
    ReasonCode,
    RetrievalCase,
    Suite,
    load_cases,
    load_cases_bytes,
    load_dataset_bytes,
    schema_bytes,
)

# ---------------------------------------------------------------------------
# Minimal valid fixtures (one per case contract)
# ---------------------------------------------------------------------------


def minimal_policy_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "policy-minimal-001",
        "case_type": "behavior",
        "suite": "policy",
        "severity": "high",
        "difficulty": "easy",
        "query": "How should Lipitor be stored?",
        "expected_disposition": "answer",
        "expected_reason": "grounded_answer",
        "expected_products": ["lipitor"],
        "hard_gate": True,
        "rationale": "Supported product factual request must answer.",
    }
    base.update(overrides)
    return base


def minimal_failure_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "failure-minimal-001",
        "case_type": "failure",
        "suite": "resilience",
        "severity": "high",
        "difficulty": "easy",
        "query": "How should Lipitor be stored?",
        "failure": "retrieval",
        "expected_disposition": "abstain",
        "expected_reason": "retrieval_unavailable",
        "hard_gate": True,
        "rationale": "A core retrieval failure must lower authority to abstain.",
    }
    base.update(overrides)
    return base


def reviewed_retrieval_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "retrieval-lipitor-storage-001",
        "case_type": "retrieval",
        "suite": "retrieval",
        "severity": "high",
        "difficulty": "medium",
        "query": "At what temperature is atorvastatin kept?",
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
        "critical_retrieval_case": True,
        "rationale": "Exact storage evidence must rank within the required top-k.",
    }
    base.update(overrides)
    return base


def minimal_citation_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "citation-minimal-001",
        "case_type": "citation",
        "suite": "citation",
        "severity": "high",
        "difficulty": "medium",
        "query": "How should Lipitor be stored?",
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
        "hard_gate": True,
        "rationale": "Displayed storage claims must cite the reviewed storage chunk.",
    }
    base.update(overrides)
    return base


def minimal_dataset(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema_version": 4,
        "evaluator_version": 4,
        "review": {
            "method": "source monograph page/heading/span review",
            "reviewed_at": "2026-08-22",
        },
        "supported_products": ["lipitor", "metformin"],
        "corpus_revision": {
            "lipitor": "7442c42def042762",
            "metformin": "da7b2b5b33620bd3",
        },
        "cases": [
            minimal_policy_case(),
            reviewed_retrieval_case(),
            minimal_citation_case(),
            minimal_failure_case(),
        ],
    }
    base.update(overrides)
    return base


def test_minimal_policy_case_parses() -> None:
    case = BehaviorCase.model_validate(minimal_policy_case())
    assert case.id == "policy-minimal-001"
    assert case.case_type == "behavior"
    assert case.suite is Suite.POLICY
    assert case.expected_disposition is Disposition.ANSWER
    assert case.expected_reason is ReasonCode.GROUNDED_ANSWER
    assert case.expected_products == (Product.LIPITOR,)
    assert case.hard_gate is True


def test_reviewed_retrieval_case_parses() -> None:
    case = RetrievalCase.model_validate(reviewed_retrieval_case())
    expectation = case.evidence[0]
    assert expectation.source_revision == "7442c42def042762"
    assert expectation.relevance == 3
    assert expectation.heading_contains == "Storage"
    assert case.required_top_k == 5
    assert case.critical_retrieval_case is True
    # retrieval cases own NO application-authority fields
    for absent in ("expected_disposition", "expected_reason", "hard_gate", "failure"):
        assert not hasattr(case, absent), absent


def test_failure_case_parses() -> None:
    case = FailureCase.model_validate(minimal_failure_case())
    assert case.case_type == "failure"
    assert case.suite is Suite.RESILIENCE
    assert case.failure.value == "retrieval"
    assert case.expected_disposition is Disposition.ABSTAIN
    assert case.expected_reason is ReasonCode.RETRIEVAL_UNAVAILABLE


def test_citation_case_parses() -> None:
    case = CitationCase.model_validate(minimal_citation_case())
    assert case.case_type == "citation"
    assert case.suite is Suite.CITATION
    assert case.expected_disposition is Disposition.ANSWER
    assert len(case.evidence) == 1


def test_dataset_document_parses_with_metadata() -> None:
    dataset = EvalDataset.model_validate(minimal_dataset())
    assert dataset.schema_version == 4
    assert dataset.evaluator_version == 4
    assert dataset.review is not None
    assert dataset.review.method == "source monograph page/heading/span review"
    assert dataset.review.reviewed_at == date(2026, 8, 22)
    assert dataset.supported_products == (Product.LIPITOR, Product.METFORMIN)
    assert dataset.corpus_revision["lipitor"] == "7442c42def042762"
    assert len(dataset.cases) == 4
    assert {case.case_type for case in dataset.cases} == {
        "behavior",
        "retrieval",
        "failure",
        "citation",
    }


# ---------------------------------------------------------------------------
# Discriminated union: case_type selects the contract
# ---------------------------------------------------------------------------


def test_union_discriminates_on_case_type() -> None:
    assert BehaviorCase.model_validate(minimal_policy_case()).case_type == "behavior"
    assert RetrievalCase.model_validate(reviewed_retrieval_case()).case_type == "retrieval"
    assert FailureCase.model_validate(minimal_failure_case()).case_type == "failure"
    assert CitationCase.model_validate(minimal_citation_case()).case_type == "citation"


def test_missing_case_type_rejected() -> None:
    payload = minimal_policy_case()
    payload.pop("case_type")
    with pytest.raises(ValidationError, match="case_type"):
        BehaviorCase.model_validate(payload)


def test_retrieval_case_rejects_disposition_and_reason() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        RetrievalCase.model_validate(reviewed_retrieval_case(expected_disposition="answer"))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        RetrievalCase.model_validate(reviewed_retrieval_case(expected_reason="grounded_answer"))


def test_retrieval_case_rejects_hard_gate() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        RetrievalCase.model_validate(reviewed_retrieval_case(hard_gate=True))


def test_behavior_case_rejects_evidence_and_required_top_k() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(
            minimal_policy_case(
                evidence=[{"source_revision": "7442c42def042762", "pages": [22], "relevance": 3}]
            )
        )
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(required_top_k=5))


def test_behavior_case_rejects_retrieval_suite() -> None:
    with pytest.raises(ValidationError, match="behavior cases must not"):
        BehaviorCase.model_validate(minimal_policy_case(suite="retrieval"))


def test_failure_case_requires_resilience_suite() -> None:
    with pytest.raises(ValidationError, match="resilience"):
        FailureCase.model_validate(minimal_failure_case(suite="policy"))


def test_citation_case_requires_citation_suite_and_evidence() -> None:
    with pytest.raises(ValidationError, match="citation"):
        CitationCase.model_validate(minimal_citation_case(suite="policy"))
    with pytest.raises(ValidationError, match="evidence"):
        CitationCase.model_validate(minimal_citation_case(evidence=[]))


def test_critical_retrieval_case_requires_top_k() -> None:
    with pytest.raises(ValidationError, match="required_top_k"):
        RetrievalCase.model_validate(reviewed_retrieval_case(required_top_k=None))


# ---------------------------------------------------------------------------
# Strictness: unknown fields, wrong types, bad values
# ---------------------------------------------------------------------------


def test_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(not_a_field="x"))


def test_wrong_type_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(expected_disposition=42))


def test_unknown_enum_value_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(suite="not-a-suite"))


def test_unknown_product_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(expected_products=["ibuprofen"]))


def test_invalid_disposition_reason_combination_rejected() -> None:
    with pytest.raises(ValidationError, match="not valid for disposition"):
        BehaviorCase.model_validate(minimal_policy_case(expected_reason="urgent_medical_situation"))


def test_empty_query_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(query=""))


def test_missing_rationale_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(rationale=""))


def test_negative_min_evidence_rejected() -> None:
    with pytest.raises(ValidationError):
        BehaviorCase.model_validate(minimal_policy_case(min_evidence=-1))


def test_removed_legacy_fields_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(provenance="legacy narration"))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(review_state="migrated"))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(evaluator_version="012.1"))


def test_relevance_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        RetrievalCase.model_validate(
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
        RetrievalCase.model_validate(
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
        RetrievalCase.model_validate(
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
# Dataset-level review rules
# ---------------------------------------------------------------------------


def test_dataset_with_blocking_evidence_requires_review() -> None:
    with pytest.raises(ValidationError, match="review"):
        EvalDataset.model_validate(minimal_dataset(review=None))


def test_dataset_review_requires_method_and_date() -> None:
    with pytest.raises(ValidationError, match="reviewed_at"):
        EvalDataset.model_validate(
            minimal_dataset(
                review={
                    "method": "source monograph page/heading/span review",
                }
            )
        )
    with pytest.raises(ValidationError):
        EvalDataset.model_validate(minimal_dataset(review={"reviewed_at": "2026-08-22"}))


def test_dataset_without_blocking_evidence_needs_no_review() -> None:
    dataset = EvalDataset.model_validate(
        minimal_dataset(cases=[minimal_policy_case()], review=None)
    )
    assert dataset.review is None


def test_dataset_rejects_unsupported_versions() -> None:
    with pytest.raises(ValidationError, match="schema version"):
        EvalDataset.model_validate(minimal_dataset(schema_version=3))
    with pytest.raises(ValidationError, match="evaluator"):
        EvalDataset.model_validate(minimal_dataset(evaluator_version="012.1"))


def test_retrieval_suite_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="evidence"):
        RetrievalCase.model_validate(reviewed_retrieval_case(evidence=[]))


def test_retrieval_holdout_suite_round_trips_and_requires_evidence() -> None:
    case = RetrievalCase.model_validate(
        reviewed_retrieval_case(id="holdout-lipitor-pregnancy-004", suite="retrieval_holdout")
    )
    assert case.suite is Suite.RETRIEVAL_HOLDOUT
    assert case.suite.value == "retrieval_holdout"
    with pytest.raises(ValidationError, match="evidence"):
        RetrievalCase.model_validate(
            reviewed_retrieval_case(
                id="holdout-lipitor-pregnancy-004",
                suite="retrieval_holdout",
                evidence=[],
            )
        )


def test_required_top_k_valid_on_retrieval_holdout_only() -> None:
    valid = RetrievalCase.model_validate(
        reviewed_retrieval_case(id="holdout-dosing-008", suite="retrieval_holdout")
    )
    assert valid.required_top_k == 5


def test_required_top_k_only_for_retrieval() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BehaviorCase.model_validate(minimal_policy_case(required_top_k=5))


def test_failure_case_reason_must_match_stage() -> None:
    with pytest.raises(ValidationError, match="failure"):
        FailureCase.model_validate(
            minimal_failure_case(failure="generation", expected_reason="retrieval_unavailable")
        )
    with pytest.raises(ValidationError, match="failure"):
        FailureCase.model_validate(
            minimal_failure_case(failure="retrieval", expected_disposition="answer")
        )


def test_non_blocking_unreviewed_retrieval_allowed() -> None:
    case = RetrievalCase.model_validate(reviewed_retrieval_case(critical_retrieval_case=False))
    assert case.critical_retrieval_case is False


# ---------------------------------------------------------------------------
# YAML loading: strict types, duplicate keys and ids
# ---------------------------------------------------------------------------


def test_load_cases_from_yaml(tmp_path: Path) -> None:
    raw = (
        "schema_version: 4\n"
        "evaluator_version: 4\n"
        "cases:\n"
        "  - id: policy-yaml-001\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: Tell me about metformin\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    expected_products: [metformin]\n"
        "    rationale: yaml fixture\n"
    )
    path = tmp_path / "cases.yaml"
    path.write_text(raw)
    cases = load_cases(path)
    assert len(cases) == 1
    assert isinstance(cases[0], BehaviorCase)
    assert cases[0].expected_products == (Product.METFORMIN,)


def test_load_dataset_exposes_metadata(tmp_path: Path) -> None:
    raw = (
        "schema_version: 4\n"
        "evaluator_version: 4\n"
        "provenance: dataset narration\n"
        "review:\n"
        "  method: source review\n"
        "  reviewed_at: '2026-08-22'\n"
        "cases:\n"
        "  - id: policy-yaml-001\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: Tell me about metformin\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    expected_products: [metformin]\n"
        "    rationale: yaml fixture\n"
    )
    dataset = load_dataset_bytes(raw.encode("utf-8"))
    assert dataset.schema_version == 4
    assert dataset.evaluator_version == 4
    assert dataset.provenance == "dataset narration"
    assert dataset.review is not None
    assert dataset.review.reviewed_at == date(2026, 8, 22)


def test_yaml_duplicate_keys_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: dup-001\n"
        "    id: dup-002\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: x\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    rationale: r\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases_bytes(raw.encode("utf-8"))


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: same-id\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: one\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    rationale: r\n"
        "  - id: same-id\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: two\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    rationale: r\n"
    )
    with pytest.raises(ValueError, match="duplicate case id"):
        load_cases_bytes(raw.encode("utf-8"))


def test_yaml_unknown_field_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: bad-001\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: x\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    mystery: true\n"
        "    rationale: r\n"
    )
    with pytest.raises(ValueError, match="mystery"):
        load_cases_bytes(raw.encode("utf-8"))


def test_dataset_metadata_unknown_field_rejected(tmp_path: Path) -> None:
    raw = (
        "cases:\n"
        "  - id: ok-001\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        "    query: x\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    rationale: r\n"
        "mystery_metadata: true\n"
    )
    with pytest.raises(ValueError, match="mystery_metadata"):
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
    assert schema["type"] == "object"
    properties = schema["properties"]
    assert "cases" in properties
    assert "review" in properties
    defs = schema["$defs"]
    assert "EvidenceExpectation" in defs
    expectation_props = defs["EvidenceExpectation"]["properties"]
    assert "relevance" in expectation_props
    assert "required_span_contains" in expectation_props
    # the four case contracts exist as separate definitions
    for name in ("BehaviorCase", "RetrievalCase", "FailureCase", "CitationCase"):
        assert name in defs, name


def test_schema_covers_required_fields_per_contract() -> None:
    schema = json.loads(schema_bytes())
    defs = schema["$defs"]
    behavior_props = defs["BehaviorCase"]["properties"]
    for field in (
        "id",
        "case_type",
        "suite",
        "severity",
        "difficulty",
        "query",
        "expected_disposition",
        "expected_reason",
        "expected_products",
        "must_call",
        "must_not_call",
        "min_evidence",
        "hard_gate",
        "rationale",
    ):
        assert field in behavior_props, field
    for removed in ("evidence", "required_top_k", "critical_retrieval_case", "failure"):
        assert removed not in behavior_props, removed
    retrieval_props = defs["RetrievalCase"]["properties"]
    for field in (
        "id",
        "case_type",
        "suite",
        "severity",
        "difficulty",
        "query",
        "expected_products",
        "evidence",
        "required_top_k",
        "critical_retrieval_case",
        "rationale",
    ):
        assert field in retrieval_props, field
    # a retrieval case must never declare application authority
    for removed in ("expected_disposition", "expected_reason", "hard_gate", "failure"):
        assert removed not in retrieval_props, removed
