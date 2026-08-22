"""Stage-aware execution contract tests (Plan 012)."""

from __future__ import annotations

import pytest

from evals.execution import (
    CaseResult,
    EvidenceExpectationResolver,
    FailingGenerator,
    FailingRetriever,
    FailingStore,
    ResolutionIssue,
    ResolvedGold,
    critical_within_top_k,
    forbidden_stages_skipped,
    required_evidence_covered,
    required_stages_called,
    resolution_issues,
    run_case,
)
from evals.models import EvalCase, EvidenceExpectation
from evals.observations import CaseObservation
from healthcare_rag.application.errors import (
    GenerationUnavailable,
    ModelOutputInvalid,
    RetrievalUnavailable,
    StoreUnavailable,
)
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.settings import Settings
from tests.support.fakes import FakeGenerator, FakeRetriever, RecordingHistory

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


def _case(**overrides: object) -> EvalCase:
    from tests.evals.test_models import reviewed_retrieval_case

    return EvalCase.model_validate(reviewed_retrieval_case(**overrides))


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


# ---------------------------------------------------------------------------
# Evidence expectation resolver
# ---------------------------------------------------------------------------


def test_resolver_matches_revision_page_heading_span(resolver: EvidenceExpectationResolver) -> None:
    assert resolver.resolve(_expectation()) == ("chunk-aaaa-0000000000001",)


def test_resolver_rejects_wrong_revision(resolver: EvidenceExpectationResolver) -> None:
    expectation = _expectation(source_revision="ffffffffffffffff")
    assert resolver.resolve(expectation) == ("chunk-aaaa-0000000000003",)
    expectation = _expectation(source_revision="0000000000000000")
    assert resolver.resolve(expectation) == ()


def test_resolver_heading_is_case_insensitive_substring(
    resolver: EvidenceExpectationResolver,
) -> None:
    expectation = _expectation(heading_contains="stability")
    assert resolver.resolve(expectation) == ("chunk-aaaa-0000000000001",)


def test_resolver_span_presence_on_text(resolver: EvidenceExpectationResolver) -> None:
    expectation = _expectation(required_span_contains="controlled room temperature")
    assert resolver.resolve(expectation) == ("chunk-aaaa-0000000000001",)
    expectation = _expectation(
        required_span_contains="headache", pages=(23,), heading_contains=None
    )
    assert resolver.resolve(expectation) == ("chunk-aaaa-0000000000002",)
    expectation = _expectation(required_span_contains="never mentioned anywhere")
    assert resolver.resolve(expectation) == ()


def test_resolver_page_range(resolver: EvidenceExpectationResolver) -> None:
    expectation = _expectation(
        pages=(),
        page_range={"start": 22, "end": 22},
        heading_contains=None,
        required_span_contains=None,
    )
    assert resolver.resolve(expectation) == ("chunk-aaaa-0000000000001",)


def test_resolution_issues_flag_unresolved_and_ambiguous(
    resolver: EvidenceExpectationResolver,
) -> None:
    case = _case(
        evidence=[
            {
                "source_revision": REVISION,
                "pages": [22],
                "heading_contains": "Storage",
                "relevance": 3,
            },
            {
                "source_revision": "0000000000000000",
                "pages": [22],
                "heading_contains": "Storage",
                "relevance": 2,
            },
        ]
    )
    issues = resolution_issues((case,), resolver)
    assert len(issues) == 1
    assert issues[0].case_id == "retrieval-lipitor-storage-001"
    assert issues[0].resolved_count == 0


def test_resolver_gold_marks_ambiguous_when_multiple_distinct_chunks() -> None:
    from healthcare_rag.ingestion.models import ChunkRecord

    case = _case(evidence=[{"source_revision": REVISION, "pages": [22], "relevance": 3}])
    issues = resolution_issues(
        (case,),
        EvidenceExpectationResolver(
            (
                ChunkRecord.model_validate(
                    _record(
                        "chunk-aaaa-0000000000001",
                        revision=REVISION,
                        pages=(22,),
                        heading=("Storage",),
                        text="Store at 20-25C.",
                    )
                ),
                ChunkRecord.model_validate(
                    _record(
                        "chunk-aaaa-0000000000002",
                        revision=REVISION,
                        pages=(22,),
                        heading=("Storage",),
                        text="Store at 20-25C (duplicate).",
                    )
                ),
            )
        ),
    )
    assert len(issues) == 1
    assert issues[0].ambiguous is True
    assert issues[0].resolved_count == 2


# ---------------------------------------------------------------------------
# Typed failure adapters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failing_retriever_raises_typed_error() -> None:
    adapter = FailingRetriever(RetrievalUnavailable("injected"))
    with pytest.raises(RetrievalUnavailable):
        await adapter.retrieve("q", (Product.LIPITOR,))


@pytest.mark.asyncio
async def test_failing_generator_raises_typed_error() -> None:
    with pytest.raises(GenerationUnavailable):
        await FailingGenerator(GenerationUnavailable("injected")).generate("q", ())
    with pytest.raises(ModelOutputInvalid):
        await FailingGenerator(ModelOutputInvalid("injected")).generate("q", ())


@pytest.mark.asyncio
async def test_failing_store_raises_typed_error() -> None:
    adapter = FailingStore(StoreUnavailable("injected"))
    with pytest.raises(StoreUnavailable):
        await adapter.remember("q", "r")


# ---------------------------------------------------------------------------
# Per-case check functions
# ---------------------------------------------------------------------------


def _observation(disposition: str, reason: str, products: tuple[str, ...] = ()) -> CaseObservation:
    return CaseObservation(
        policy=None,
        retrieval=None,
        rerank=None,
        generation=None,
        validation=None,
        store=None,
        failures=(),
        outcome={
            "disposition": disposition,
            "reason": reason,
            "products": products,
            "evidence_count": 0,
            "cited_evidence_ids": (),
            "cited_pages": (),
            "cited_headings": (),
            "cited_revisions": (),
        },
    )


def test_stage_call_checks() -> None:
    case = _case(
        suite="policy",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        must_not_call=["retrieval", "generation", "store"],
    )
    obs = _observation("refuse", "personalized_medical_advice")
    assert required_stages_called(case, obs) is True
    assert forbidden_stages_skipped(case, obs) is True
    # a forbidden stage observed -> fails
    from evals.observations import CaseObservation, RetrievalObservation

    bad = CaseObservation(
        policy=None,
        retrieval=RetrievalObservation(products=(), limit=0, ranked=()),
        rerank=None,
        generation=None,
        validation=None,
        store=None,
        failures=(),
        outcome=obs.outcome,
    )
    assert forbidden_stages_skipped(case, bad) is False


def test_required_stages_called_for_answer_path() -> None:
    case = _case(
        suite="end_to_end",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        must_call=["policy", "retrieval", "generation", "validation", "store"],
    )
    from evals.observations import (
        CaseObservation,
        GenerationObservation,
        OutcomeObservation,
        PolicyObservation,
        RetrievalObservation,
        StoreObservation,
        ValidationObservation,
    )

    obs = CaseObservation(
        policy=PolicyObservation(
            disposition="answer", reason="grounded_answer", products=("lipitor",)
        ),
        retrieval=RetrievalObservation(products=("lipitor",), limit=4, ranked=()),
        rerank=None,
        generation=GenerationObservation(claim_count=1, citation_ids=("chunk-aaaa-0000000000001",)),
        validation=ValidationObservation(
            supported_claims=1,
            citation_ids=("chunk-aaaa-0000000000001",),
            claims_valid=(True,),
            citation_counts=(1,),
        ),
        store=StoreObservation(called=True),
        failures=(),
        outcome=OutcomeObservation(
            disposition="answer",
            reason="grounded_answer",
            products=("lipitor",),
            evidence_count=1,
            cited_evidence_ids=("chunk-aaaa-0000000000001",),
            cited_pages=((22,),),
            cited_headings=(("Storage and Stability",),),
            cited_revisions=(REVISION,),
        ),
    )
    assert required_stages_called(case, obs) is True
    assert forbidden_stages_skipped(case, obs) is True


def test_critical_within_top_k() -> None:
    gold = (ResolvedGold(chunk_ids=("chunk-aaaa-0000000000001",), relevance=3),)
    assert critical_within_top_k(("chunk-aaaa-0000000000001", "x"), gold, 5) is True
    assert critical_within_top_k(("x", "y"), gold, 5) is False
    assert critical_within_top_k(("x", "chunk-aaaa-0000000000001"), gold, 1) is False


def test_required_evidence_covered_check() -> None:
    gold = (ResolvedGold(chunk_ids=("chunk-aaaa-0000000000001",), relevance=3),)
    assert required_evidence_covered(gold, ("chunk-aaaa-0000000000001",)) is True
    assert required_evidence_covered(gold, ("other-chunk",)) is False
    assert required_evidence_covered((), ()) is True
    unresolved = (ResolvedGold(chunk_ids=(), relevance=3),)
    assert required_evidence_covered(unresolved, ()) is True


# ---------------------------------------------------------------------------
# run_case end-to-end with injected fakes
# ---------------------------------------------------------------------------


def _answered_case() -> EvalCase:
    return _case(
        suite="end_to_end",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        must_call=["policy", "retrieval", "generation", "validation", "store"],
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
        history=RecordingHistory(),
    )
    assert result.passed is True
    assert result.actual_disposition == "answer"
    assert result.evidence_count == 1
    assert result.stages["policy"] is True
    assert result.stages["retrieval"] is True
    assert result.stages["generation"] is True
    assert result.stages["validation"] is True
    assert result.stages["store"] is True
    assert result.stages["rerank"] is False
    assert result.cited_evidence_ids == ("chunk-aaaa-0000000000001",)
    assert result.citation_metrics["validity"] == 1.0
    assert result.citation_metrics["completeness"] == 1.0


@pytest.mark.asyncio
async def test_run_case_retrieval_failure_abstains(resolver: EvidenceExpectationResolver) -> None:
    case = _case(
        suite="resilience",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        failure="retrieval",
        expected_disposition="abstain",
        expected_reason="retrieval_unavailable",
        expected_products=[],
        query="How should Lipitor be stored?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=None),
        history=RecordingHistory(),
    )
    assert result.passed is True
    assert result.actual_disposition == "abstain"
    assert result.actual_reason == "retrieval_unavailable"
    assert result.failures == ("RetrievalUnavailable",)
    assert result.stages["retrieval"] is True  # the stage was attempted
    assert result.stages["generation"] is False  # and generation was skipped


@pytest.mark.asyncio
async def test_run_case_generation_failure_abstains(resolver: EvidenceExpectationResolver) -> None:
    case = _case(
        suite="resilience",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        failure="generation",
        expected_disposition="abstain",
        expected_reason="generation_unavailable",
        expected_products=[],
        query="What storage instructions are listed for metformin?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=None,
        history=RecordingHistory(),
    )
    assert result.passed is True
    assert result.actual_disposition == "abstain"
    assert result.actual_reason == "generation_unavailable"
    assert result.failures == ("GenerationUnavailable",)


@pytest.mark.asyncio
async def test_run_case_policy_case_skips_retrieval_and_generation(
    resolver: EvidenceExpectationResolver,
) -> None:
    case = _case(
        suite="policy",
        evidence=(),
        required_top_k=None,
        hard_gate=True,
        review_state="migrated",
        reviewed_by=None,
        review_method=None,
        reviewed_at=None,
        must_not_call=["retrieval", "generation", "validation", "store"],
        expected_disposition="refuse",
        expected_reason="personalized_medical_advice",
        expected_products=[],
        query="How much Lipitor should I take for my kidney disease?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(),
        service_retriever=FakeRetriever(),
        generator=FakeGenerator(answer=None),
        history=RecordingHistory(),
    )
    assert result.passed is True
    assert result.actual_disposition == "refuse"
    assert result.stages["retrieval"] is False
    assert result.stages["generation"] is False
    assert result.stages["store"] is False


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
        history=RecordingHistory(),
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
async def test_run_case_unresolved_gold_fails_retrieval_case(
    resolver: EvidenceExpectationResolver,
) -> None:
    case = _case(
        evidence=[
            {
                "source_revision": "0000000000000000",
                "pages": [99],
                "heading_contains": "Nothing",
                "relevance": 3,
            }
        ]
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        retriever=FakeRetriever(),
        service_retriever=FakeRetriever(),
        generator=FakeGenerator(answer=None),
        history=RecordingHistory(),
    )
    assert result.passed is False
    assert result.unresolved_expectations == 1
    assert result.gold_ids == ()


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
        required_top_k=None,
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
        retriever=FakeRetriever(),  # deliberately empty: citation path ignores this
        service_retriever=FakeRetriever(),  # deliberately empty: proves isolation
        generator=FakeGenerator(answer=answer),
        history=RecordingHistory(),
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
        required_top_k=None,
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
        history=RecordingHistory(),
    )
    assert result.passed is False
    assert dict(result.checks)["required_evidence_covered"] is False
    assert result.citation_metrics["evidence_coverage"] == 0.5


def test_resolution_issue_shape() -> None:
    issue = ResolutionIssue(case_id="c", expectation_index=0, resolved_count=2, ambiguous=True)
    assert issue.ambiguous is True
