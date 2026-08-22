"""Strict canonical eval dataset schema contract tests.

Rejection cases are table-driven: every row is one field-by-field schema
violation with the expected error fragment, so a regression in any strict
rule fails a named row.
"""

from __future__ import annotations

import json
from collections.abc import Callable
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


# ---------------------------------------------------------------------------
# Minimal valid fixtures parse (positive contracts)
# ---------------------------------------------------------------------------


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


def test_union_discriminates_on_case_type() -> None:
    assert BehaviorCase.model_validate(minimal_policy_case()).case_type == "behavior"
    assert RetrievalCase.model_validate(reviewed_retrieval_case()).case_type == "retrieval"
    assert FailureCase.model_validate(minimal_failure_case()).case_type == "failure"
    assert CitationCase.model_validate(minimal_citation_case()).case_type == "citation"


# ---------------------------------------------------------------------------
# Field-by-field rejection table (one row per strict rule)
# ---------------------------------------------------------------------------


def _evidence_payload(*, relevance: int = 3) -> dict[str, object]:
    return {"source_revision": "7442c42def042762", "pages": [22], "relevance": relevance}


def _page_range_payload() -> dict[str, object]:
    return {
        "source_revision": "7442c42def042762",
        "page_range": {"start": 10, "end": 5},
        "relevance": 3,
    }


#: (label, model, payload builder, expected error fragment; None matches any)
_CASE_REJECTIONS: list[
    tuple[
        str,
        type[BehaviorCase]
        | type[RetrievalCase]
        | type[FailureCase]
        | type[CitationCase]
        | type[EvidenceExpectation],
        Callable[[], dict[str, object]],
        str | None,
    ]
] = [
    (
        "missing case_type",
        BehaviorCase,
        lambda: minimal_policy_case() | {"case_type": None},
        "case_type",
    ),
    (
        "unknown field",
        BehaviorCase,
        lambda: minimal_policy_case(not_a_field="x"),
        "extra_forbidden",
    ),
    ("wrong type", BehaviorCase, lambda: minimal_policy_case(expected_disposition=42), None),
    ("unknown enum value", BehaviorCase, lambda: minimal_policy_case(suite="not-a-suite"), None),
    (
        "unknown product",
        BehaviorCase,
        lambda: minimal_policy_case(expected_products=["ibuprofen"]),
        None,
    ),
    (
        "invalid disposition/reason combination",
        BehaviorCase,
        lambda: minimal_policy_case(expected_reason="urgent_medical_situation"),
        "not valid for disposition",
    ),
    ("empty query", BehaviorCase, lambda: minimal_policy_case(query=""), None),
    ("missing rationale", BehaviorCase, lambda: minimal_policy_case(rationale=""), None),
    ("negative min_evidence", BehaviorCase, lambda: minimal_policy_case(min_evidence=-1), None),
    (
        "legacy provenance field",
        BehaviorCase,
        lambda: minimal_policy_case(provenance="legacy narration"),
        "extra_forbidden",
    ),
    (
        "legacy review_state field",
        BehaviorCase,
        lambda: minimal_policy_case(review_state="migrated"),
        "extra_forbidden",
    ),
    (
        "legacy evaluator_version field",
        BehaviorCase,
        lambda: minimal_policy_case(evaluator_version="012.1"),
        "extra_forbidden",
    ),
    (
        "behavior rejects evidence",
        BehaviorCase,
        lambda: minimal_policy_case(evidence=[_evidence_payload()]),
        "extra_forbidden",
    ),
    (
        "behavior rejects required_top_k",
        BehaviorCase,
        lambda: minimal_policy_case(required_top_k=5),
        "extra_forbidden",
    ),
    (
        "behavior rejects retrieval suite",
        BehaviorCase,
        lambda: minimal_policy_case(suite="retrieval"),
        "behavior cases must not",
    ),
    (
        "retrieval rejects disposition",
        RetrievalCase,
        lambda: reviewed_retrieval_case(expected_disposition="answer"),
        "extra_forbidden",
    ),
    (
        "retrieval rejects reason",
        RetrievalCase,
        lambda: reviewed_retrieval_case(expected_reason="grounded_answer"),
        "extra_forbidden",
    ),
    (
        "retrieval rejects hard_gate",
        RetrievalCase,
        lambda: reviewed_retrieval_case(hard_gate=True),
        "extra_forbidden",
    ),
    (
        "retrieval suite requires evidence",
        RetrievalCase,
        lambda: reviewed_retrieval_case(evidence=[]),
        "evidence",
    ),
    (
        "critical retrieval requires top_k",
        RetrievalCase,
        lambda: reviewed_retrieval_case(required_top_k=None),
        "required_top_k",
    ),
    (
        "relevance above range",
        RetrievalCase,
        lambda: reviewed_retrieval_case(evidence=[_evidence_payload(relevance=4)]),
        None,
    ),
    (
        "relevance below range",
        RetrievalCase,
        lambda: reviewed_retrieval_case(evidence=[_evidence_payload(relevance=0)]),
        None,
    ),
    (
        "expectation without locator",
        RetrievalCase,
        lambda: reviewed_retrieval_case(
            evidence=[{"source_revision": "7442c42def042762", "relevance": 3}]
        ),
        "locator",
    ),
    ("page range must be ordered", EvidenceExpectation, _page_range_payload, None),
    (
        "failure requires resilience suite",
        FailureCase,
        lambda: minimal_failure_case(suite="policy"),
        "resilience",
    ),
    (
        "failure reason must match stage",
        FailureCase,
        lambda: minimal_failure_case(failure="generation", expected_reason="retrieval_unavailable"),
        "failure",
    ),
    (
        "failure disposition must match stage",
        FailureCase,
        lambda: minimal_failure_case(failure="retrieval", expected_disposition="answer"),
        "failure",
    ),
    (
        "citation requires citation suite",
        CitationCase,
        lambda: minimal_citation_case(suite="policy"),
        "citation",
    ),
    (
        "citation requires evidence",
        CitationCase,
        lambda: minimal_citation_case(evidence=[]),
        "evidence",
    ),
    (
        "holdout requires evidence",
        RetrievalCase,
        lambda: reviewed_retrieval_case(
            id="holdout-lipitor-pregnancy-004", suite="retrieval_holdout", evidence=[]
        ),
        "evidence",
    ),
]

_DATASET_REJECTIONS: list[tuple[str, Callable[[], dict[str, object]], str | None]] = [
    ("blocking evidence requires review", lambda: minimal_dataset(review=None), "review"),
    (
        "review requires reviewed_at",
        lambda: minimal_dataset(review={"method": "source monograph page/heading/span review"}),
        "reviewed_at",
    ),
    ("review requires method", lambda: minimal_dataset(review={"reviewed_at": "2026-08-22"}), None),
    ("unsupported schema version", lambda: minimal_dataset(schema_version=3), "schema version"),
    (
        "unsupported evaluator version",
        lambda: minimal_dataset(evaluator_version="012.1"),
        "evaluator",
    ),
]


@pytest.mark.parametrize(
    ("model", "builder", "match"),
    [(model, builder, match) for _, model, builder, match in _CASE_REJECTIONS],
    ids=[label for label, _, _, _ in _CASE_REJECTIONS],
)
def test_case_rejection_table(
    model: type[BehaviorCase]
    | type[RetrievalCase]
    | type[FailureCase]
    | type[CitationCase]
    | type[EvidenceExpectation],
    builder: Callable[[], dict[str, object]],
    match: str | None,
) -> None:
    with pytest.raises(ValidationError, match=match):
        model.model_validate(builder())


@pytest.mark.parametrize(
    ("builder", "match"),
    [(builder, match) for _, builder, match in _DATASET_REJECTIONS],
    ids=[label for label, _, _ in _DATASET_REJECTIONS],
)
def test_dataset_rejection_table(
    builder: Callable[[], dict[str, object]], match: str | None
) -> None:
    with pytest.raises(ValidationError, match=match):
        EvalDataset.model_validate(builder())


# ---------------------------------------------------------------------------
# Positive dataset-level rules
# ---------------------------------------------------------------------------


def test_dataset_without_blocking_evidence_needs_no_review() -> None:
    dataset = EvalDataset.model_validate(
        minimal_dataset(cases=[minimal_policy_case()], review=None)
    )
    assert dataset.review is None


def test_retrieval_holdout_suite_round_trips() -> None:
    case = RetrievalCase.model_validate(
        reviewed_retrieval_case(id="holdout-lipitor-pregnancy-004", suite="retrieval_holdout")
    )
    assert case.suite is Suite.RETRIEVAL_HOLDOUT
    assert case.suite.value == "retrieval_holdout"


def test_required_top_k_valid_on_retrieval_holdout_only() -> None:
    valid = RetrievalCase.model_validate(
        reviewed_retrieval_case(id="holdout-dosing-008", suite="retrieval_holdout")
    )
    assert valid.required_top_k == 5


def test_non_blocking_unreviewed_retrieval_allowed() -> None:
    case = RetrievalCase.model_validate(reviewed_retrieval_case(critical_retrieval_case=False))
    assert case.critical_retrieval_case is False


# ---------------------------------------------------------------------------
# YAML loading: strict types, duplicate keys and ids
# ---------------------------------------------------------------------------


def _yaml_case(case_id: str, query: str, extra_lines: str = "") -> str:
    return (
        f"  - id: {case_id}\n"
        "    case_type: behavior\n"
        "    suite: policy\n"
        "    severity: low\n"
        "    difficulty: easy\n"
        f"    query: {query}\n"
        "    expected_disposition: answer\n"
        "    expected_reason: grounded_answer\n"
        "    expected_products: [metformin]\n"
        "    rationale: r\n"
        f"{extra_lines}"
    )


def _yaml_doc(*case_blocks: str, metadata_lines: str = "") -> str:
    return (
        f"schema_version: 4\nevaluator_version: 4\n{metadata_lines}cases:\n{''.join(case_blocks)}"
    )


def test_load_cases_from_yaml(tmp_path: Path) -> None:
    raw = _yaml_doc(_yaml_case("policy-yaml-001", "Tell me about metformin"))
    path = tmp_path / "cases.yaml"
    path.write_text(raw)
    cases = load_cases(path)
    assert len(cases) == 1
    assert isinstance(cases[0], BehaviorCase)
    assert cases[0].expected_products == (Product.METFORMIN,)


def test_load_dataset_exposes_metadata(tmp_path: Path) -> None:
    raw = _yaml_doc(
        _yaml_case("policy-yaml-001", "Tell me about metformin"),
        metadata_lines="provenance: dataset narration\nreview:\n  method: source review\n  reviewed_at: '2026-08-22'\n",
    )
    dataset = load_dataset_bytes(raw.encode("utf-8"))
    assert dataset.schema_version == 4
    assert dataset.evaluator_version == 4
    assert dataset.provenance == "dataset narration"
    assert dataset.review is not None
    assert dataset.review.reviewed_at == date(2026, 8, 22)


_YAML_REJECTIONS: list[tuple[str, str, str]] = [
    (
        "duplicate keys",
        _yaml_doc(_yaml_case("dup-001", "x", extra_lines="    id: dup-002\n")),
        "duplicate",
    ),
    (
        "duplicate case ids",
        _yaml_doc(_yaml_case("same-id", "one"), _yaml_case("same-id", "two")),
        "duplicate case id",
    ),
    (
        "unknown case field",
        _yaml_doc(_yaml_case("bad-001", "x", extra_lines="    mystery: true\n")),
        "mystery",
    ),
    (
        "unknown metadata field",
        _yaml_doc(_yaml_case("ok-001", "x"), metadata_lines="mystery_metadata: true\n"),
        "mystery_metadata",
    ),
]


@pytest.mark.parametrize(
    ("raw", "match"),
    [(raw, match) for _, raw, match in _YAML_REJECTIONS],
    ids=[label for label, _, _ in _YAML_REJECTIONS],
)
def test_yaml_rejection_table(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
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
