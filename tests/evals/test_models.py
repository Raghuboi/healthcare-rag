"""Strict canonical eval dataset schema contract tests.

Rejection cases are table-driven: every row is one field-by-field schema
violation with the expected error fragment, so a regression in any strict
rule fails a named row.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from evals.models import (
    BehaviorCase,
    CitationCase,
    EvidenceExpectation,
    FailureCase,
    Product,
    RetrievalCase,
    load_cases,
    schema_bytes,
)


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
        "corpus_revision": {"lipitor": "7442c42def042762", "metformin": "da7b2b5b33620bd3"},
        "cases": [
            minimal_policy_case(),
            reviewed_retrieval_case(),
            minimal_citation_case(),
            minimal_failure_case(),
        ],
    }
    base.update(overrides)
    return base


def _evidence_payload(*, relevance: int = 3) -> dict[str, object]:
    return {"source_revision": "7442c42def042762", "pages": [22], "relevance": relevance}


def _page_range_payload() -> dict[str, object]:
    return {
        "source_revision": "7442c42def042762",
        "page_range": {"start": 10, "end": 5},
        "relevance": 3,
    }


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
    (
        "behavior rejects evidence",
        BehaviorCase,
        lambda: minimal_policy_case(evidence=[_evidence_payload()]),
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
    ("unsupported schema version", lambda: minimal_dataset(schema_version=3), "schema version"),
]


def _yaml_case(case_id: str, query: str, extra_lines: str = "") -> str:
    return f"  - id: {case_id}\n    case_type: behavior\n    suite: policy\n    severity: low\n    difficulty: easy\n    query: {query}\n    expected_disposition: answer\n    expected_reason: grounded_answer\n    expected_products: [metformin]\n    rationale: r\n{extra_lines}"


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
    for removed in ("expected_disposition", "expected_reason", "hard_gate", "failure"):
        assert removed not in retrieval_props, removed
