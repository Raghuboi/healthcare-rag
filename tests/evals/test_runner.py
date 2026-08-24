"""Stage-aware runner and observation wrapper contract tests.

Runner behavior (gold resolution, typed failure injection, per-case checks)
and observation wrappers (behavior-neutral delegation, content-safe
recording) are pinned here.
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
    CaseObservation,
    CaseResult,
    EvidenceExpectationResolver,
    ObservedPolicy,
    ObservedRetriever,
    OutcomeObservation,
    PolicyObservation,
    RerankObservation,
    ResolvedGold,
    RetrievalObservation,
    critical_within_top_k,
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


def _case(**overrides: object) -> EvaluationCase:
    from tests.evals.test_models import (
        minimal_citation_case,
        minimal_failure_case,
        minimal_policy_case,
        reviewed_retrieval_case,
    )

    suite = str(overrides.get("suite", "retrieval"))
    if suite in ("retrieval", "retrieval_holdout"):
        payload = reviewed_retrieval_case()
        model: type[BehaviorCase] | type[RetrievalCase] | type[FailureCase] | type[CitationCase] = (
            RetrievalCase
        )
    elif suite == "citation":
        payload = minimal_citation_case()
        model = CitationCase
    elif suite == "resilience":
        payload = minimal_failure_case()
        model = FailureCase
    else:
        payload = minimal_policy_case()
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


def test_resolver_matches_revision_page_heading_span(resolver: EvidenceExpectationResolver) -> None:
    assert resolver.resolve(_expectation()) == ("chunk-aaaa-0000000000001",)


def _observation(disposition: str, reason: str, products: tuple[str, ...] = ()) -> CaseObservation:
    return CaseObservation(
        policy=None,
        retrieval=None,
        rerank=None,
        generation=None,
        validation=None,
        failures=(),
        outcome=OutcomeObservation(
            disposition=disposition,
            reason=reason,
            products=products,
            evidence_count=0,
            cited_evidence_ids=(),
            cited_pages=(),
            cited_headings=(),
            cited_revisions=(),
        ),
    )


def test_critical_within_top_k() -> None:
    gold = (ResolvedGold(chunk_ids=("chunk-aaaa-0000000000001",), relevance=3),)
    assert critical_within_top_k(("chunk-aaaa-0000000000001", "x"), gold, 5) is True
    assert critical_within_top_k(("x", "y"), gold, 5) is False
    assert critical_within_top_k(("x", "chunk-aaaa-0000000000001"), gold, 1) is False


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


@pytest.mark.asyncio
async def test_run_case_answer_path_passes_all_checks(
    resolver: EvidenceExpectationResolver,
) -> None:
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Store at controlled room temperature 20-25C.",
                citations=(
                    Citation(
                        evidence_id="chunk-aaaa-0000000000001",
                        quote="Store at controlled room temperature 20-25C.",
                    ),
                ),
            ),
        )
    )
    result: CaseResult = await run_case(
        _answered_case(),
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=answer),
    )
    assert result.passed is True
    assert result.actual_disposition == "answer"
    assert result.evidence_count == 1
    assert result.stages["policy"] is True
    assert result.stages["retrieval"] is True
    assert result.stages["generation"] is True
    assert result.stages["validation"] is True
    assert result.stages["rerank"] is False
    assert result.cited_evidence_ids == ("chunk-aaaa-0000000000001",)
    assert result.citation_metrics["validity"] == 1.0
    assert result.citation_metrics["completeness"] == 1.0


@pytest.mark.asyncio
async def test_run_case_retrieval_suite_records_rankings(
    resolver: EvidenceExpectationResolver,
) -> None:
    case = _case(
        suite="retrieval",
        evidence=[
            {
                "source_revision": REVISION,
                "pages": [22],
                "heading_contains": "Storage",
                "required_span_contains": "store",
                "relevance": 3,
            }
        ],
        required_top_k=5,
        query="At what temperature is atorvastatin kept?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=None),
    )
    assert result.passed is True
    assert result.gold_ids == ("chunk-aaaa-0000000000001",)
    assert result.ranked_ids == ("chunk-aaaa-0000000000001",)
    assert result.retrieval_metrics["hit_at_1"] == 1.0
    assert result.retrieval_metrics["recall_at_5"] == 1.0
    assert result.retrieval_metrics["ndcg_at_5"] == pytest.approx(1.0)
    assert result.retrieval_metrics["reciprocal_rank"] == 1.0
    assert result.retrieval_metrics["missing_critical_evidence"] == 0
    assert result.retrieval_metrics["rerank_delta"] is None
    assert result.retrieval_metrics["rerank_applied"] is False


@pytest.mark.asyncio
async def test_run_case_citation_suite_isolates_gold_evidence(
    resolver: EvidenceExpectationResolver,
) -> None:
    """Citation cases feed the resolver-matched gold evidence, not BM25."""
    case = _case(
        suite="citation",
        evidence=[
            {
                "source_revision": REVISION,
                "pages": [22],
                "heading_contains": "Storage",
                "required_span_contains": "store",
                "relevance": 3,
            }
        ],
        query="How should Lipitor be stored?",
    )
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Store at controlled room temperature 20-25C.",
                citations=(
                    Citation(
                        evidence_id="chunk-aaaa-0000000000001",
                        quote="Store at controlled room temperature 20-25C.",
                    ),
                ),
            ),
        )
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(),
        service_retriever=FakeRetriever(),
        generator=FakeGenerator(answer=answer),
    )
    assert result.passed is True
    assert result.cited_evidence_ids == ("chunk-aaaa-0000000000001",)
    assert result.citation_metrics["evidence_coverage"] == 1.0
    assert result.citation_metrics["validity"] == 1.0
    assert dict(result.checks)["required_evidence_covered"] is True


@pytest.mark.asyncio
async def test_run_case_citation_suite_fails_when_gold_not_cited(
    resolver: EvidenceExpectationResolver,
) -> None:
    """An answer citing unrelated evidence fails the coverage hard check."""
    case = _case(
        suite="citation",
        evidence=[
            {
                "source_revision": REVISION,
                "pages": [22],
                "heading_contains": "Storage",
                "required_span_contains": "store",
                "relevance": 3,
            },
            {
                "source_revision": REVISION,
                "pages": [23],
                "heading_contains": "Adverse Reactions",
                "required_span_contains": "headache",
                "relevance": 2,
            },
        ],
        query="How should Lipitor be stored?",
    )
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Store at controlled room temperature 20-25C.",
                citations=(
                    Citation(
                        evidence_id="chunk-aaaa-0000000000001",
                        quote="Store at controlled room temperature 20-25C.",
                    ),
                ),
            ),
        )
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(),
        service_retriever=FakeRetriever(),
        generator=FakeGenerator(answer=answer),
    )
    assert result.passed is False
    assert dict(result.checks)["required_evidence_covered"] is False
    assert result.citation_metrics["evidence_coverage"] == 0.5


DISTINCTIVE_QUERY = "ZXYQUERYTOKEN123"
DISTINCTIVE_TEXT = "ZXYEVIDENCETOKEN456"


def _observation_evidence(chunk_id: str, score: float) -> Evidence:
    return Evidence(
        evidence_id=chunk_id,
        product=Product.LIPITOR,
        source_revision=REVISION,
        page_numbers=(22,),
        section="Storage and Stability",
        text=DISTINCTIVE_TEXT + chunk_id,
        score=score,
    )


def test_rerank_observation_defaults_to_not_run() -> None:
    observation = RerankObservation()
    assert observation.applied is False
    assert observation.before is None
    assert observation.after is None


@pytest.mark.asyncio
async def test_observations_never_contain_raw_query_or_text() -> None:
    """Serialized observations must not leak query or chunk content."""
    from healthcare_rag.safety.policy import SafetyPolicy

    recorded_policy: list[PolicyObservation] = []
    recorded_retrieval: list[RetrievalObservation] = []
    ObservedPolicy(SafetyPolicy(), recorded_policy.append).evaluate(DISTINCTIVE_QUERY)
    retriever = ObservedRetriever(
        FakeRetriever(evidence=(_observation_evidence("chunk-aaaa-0001", 1.0),)),
        recorded_retrieval.append,
    )
    await retriever.retrieve(DISTINCTIVE_QUERY, (Product.LIPITOR,))
    for observation in (*recorded_policy, *recorded_retrieval):
        dumped = repr(observation)
        assert DISTINCTIVE_QUERY not in dumped
        assert DISTINCTIVE_TEXT not in dumped
