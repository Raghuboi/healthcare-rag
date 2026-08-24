"""Stage-aware runner and observation wrapper contract tests.

Runner behavior (gold resolution, typed failure injection, per-case checks)
is pinned here; report-format and metric-formula detail is covered by the
deterministic eval runs and the metric tests in ``test_metrics.py``.
"""

from __future__ import annotations

import pytest

from evals.models import (
    BehaviorCase,
    CitationCase,
    EvaluationCase,
    EvidenceExpectation,
    FailureCase,
    RetrievalCase,
)
from evals.runner import (
    CaseResult,
    EvidenceExpectationResolver,
    run_case,
)
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.settings import Settings
from tests.support.fakes import FakeGenerator, FakeRetriever

REVISION = "7442c42def042762"


def _record(
    chunk_id: str,
    *,
    revision: str = REVISION,
    pages: tuple[int, ...] = (22,),
    heading: tuple[str, ...] = ("Storage and Stability",),
    text: str = "Store at controlled room temperature.",
) -> object:
    return {
        "chunk_id": chunk_id,
        "schema_version": "1",
        "product": Product.LIPITOR,
        "source_sha256": "a" * 64,
        "source_revision": revision,
        "content_sha256": "b" * 64,
        "parser_fingerprint": "docling-2",
        "chunker_fingerprint": "hybrid-1",
        "page_numbers": pages,
        "heading_path": heading,
        "text": text,
        "contextualized": text,
        "token_count": len(text.split()),
        "embedding_model": None,
        "embedding_fingerprint": None,
        "source_span": None,
    }


def _minimal_policy_case(**overrides: object) -> dict[str, object]:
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


def _minimal_failure_case(**overrides: object) -> dict[str, object]:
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


def _reviewed_retrieval_case(**overrides: object) -> dict[str, object]:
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
                "source_revision": REVISION,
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


def _minimal_citation_case(**overrides: object) -> dict[str, object]:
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
                "source_revision": REVISION,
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


def _case(**overrides: object) -> EvaluationCase:
    suite = str(overrides.get("suite", "retrieval"))
    if suite in ("retrieval", "retrieval_holdout"):
        payload = _reviewed_retrieval_case()
        model = RetrievalCase
    elif suite == "citation":
        payload = _minimal_citation_case()
        model = CitationCase
    elif suite == "resilience":
        payload = _minimal_failure_case()
        model = FailureCase
    else:
        payload = _minimal_policy_case()
        model = BehaviorCase
    payload.update(overrides)
    return model.model_validate(payload)


@pytest.fixture()
def resolver() -> EvidenceExpectationResolver:
    from healthcare_rag.ingestion.models import ChunkRecord

    records = (
        ChunkRecord.model_validate(
            _record(
                "chunk-aaaa-0000000000001",
                revision=REVISION,
                pages=(22,),
                heading=("Storage and Stability",),
                text="Store at controlled room temperature 20-25C.",
            )
        ),
        ChunkRecord.model_validate(
            _record(
                "chunk-aaaa-0000000000002",
                revision=REVISION,
                pages=(23,),
                heading=("Adverse Reactions",),
                text="Common adverse reactions include headache.",
            )
        ),
        ChunkRecord.model_validate(
            _record(
                "chunk-aaaa-0000000000003",
                revision="ffffffffffffffff",
                pages=(22,),
                heading=("Storage and Stability",),
                text="Store under a different revision note.",
            )
        ),
    )
    return EvidenceExpectationResolver(records)


def _expectation(**overrides: object) -> EvidenceExpectation:
    base: dict[str, object] = {
        "source_revision": REVISION,
        "pages": (22,),
        "heading_contains": "Storage",
        "required_span_contains": "store",
        "relevance": 3,
    }
    base.update(overrides)
    return EvidenceExpectation.model_validate(base)


def _answered_case() -> EvaluationCase:
    return _case(
        suite="end_to_end",
        hard_gate=True,
        must_call=["policy", "retrieval", "generation", "validation"],
        must_not_call=[],
        min_evidence=1,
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


def _answer_citing(chunk_id: str = "chunk-aaaa-0000000000001") -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Store at controlled room temperature 20-25C.",
                citations=(
                    Citation(
                        evidence_id=chunk_id, quote="Store at controlled room temperature 20-25C."
                    ),
                ),
            ),
        )
    )


@pytest.mark.asyncio
async def test_run_case_answer_path_passes_all_checks(
    resolver: EvidenceExpectationResolver,
) -> None:
    result: CaseResult = await run_case(
        _answered_case(),
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=_answer_citing()),
    )
    assert result.passed is True
    assert result.actual_disposition == "answer"
    assert result.evidence_count == 1
    assert result.stages["policy"] is True
    assert result.stages["retrieval"] is True
    assert result.stages["generation"] is True
    assert result.stages["validation"] is True
    assert result.citation_metrics["validity"] == 1.0
    assert result.citation_metrics["completeness"] == 1.0


def _fake_result(case: EvaluationCase, *, passed: bool = True) -> CaseResult:
    """Minimal passing CaseResult used by report tests."""
    from evals.models import expected_products_of
    from evals.runner import OutcomeObservation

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
