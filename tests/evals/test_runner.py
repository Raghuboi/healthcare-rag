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
    FailingGenerator,
    FailingRetriever,
    GenerationObservation,
    ObservedGenerator,
    ObservedPolicy,
    ObservedRetriever,
    OutcomeObservation,
    PolicyObservation,
    RerankObservation,
    ResolutionIssue,
    ResolvedGold,
    RetrievalObservation,
    ValidationObservation,
    critical_within_top_k,
    forbidden_stages_skipped,
    required_evidence_covered,
    required_stages_called,
    resolution_issues,
    run_case,
)
from healthcare_rag.application.errors import (
    GenerationUnavailable,
    ModelOutputInvalid,
    RetrievalUnavailable,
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


def test_stage_call_checks() -> None:
    case = _case(
        suite="policy",
        hard_gate=True,
        must_not_call=["retrieval", "generation"],
    )
    obs = _observation("refuse", "personalized_medical_advice")
    assert required_stages_called(case, obs) is True
    assert forbidden_stages_skipped(case, obs) is True
    # a forbidden stage observed -> fails
    bad = CaseObservation(
        policy=None,
        retrieval=RetrievalObservation(products=(), limit=0, ranked=()),
        rerank=None,
        generation=None,
        validation=None,
        failures=(),
        outcome=obs.outcome,
    )
    assert forbidden_stages_skipped(case, bad) is False


def test_required_stages_called_for_answer_path() -> None:
    case = _case(
        suite="end_to_end",
        hard_gate=True,
        must_call=["policy", "retrieval", "generation", "validation"],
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
async def test_run_case_retrieval_failure_abstains(resolver: EvidenceExpectationResolver) -> None:
    case = _case(
        suite="resilience",
        failure="retrieval",
        query="How should Lipitor be stored?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=FakeGenerator(answer=None),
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
        failure="generation",
        expected_reason="generation_unavailable",
        query="What storage instructions are listed for metformin?",
    )
    result = await run_case(
        case,
        resolver=resolver,
        settings=Settings(generator="extractive"),
        service_retriever=FakeRetriever(evidence=(_fake_evidence(),)),
        generator=None,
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
        hard_gate=True,
        must_not_call=["retrieval", "generation", "validation"],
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
    )
    assert result.passed is True
    assert result.actual_disposition == "refuse"
    assert result.stages["retrieval"] is False
    assert result.stages["generation"] is False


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


def test_resolution_issue_shape() -> None:
    issue = ResolutionIssue(case_id="c", expectation_index=0, resolved_count=2, ambiguous=True)
    assert issue.ambiguous is True


# ---------------------------------------------------------------------------
# Observation wrappers: behavior neutrality and content safety
# ---------------------------------------------------------------------------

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


def test_observed_policy_is_behavior_neutral_and_records() -> None:
    from healthcare_rag.safety.policy import SafetyPolicy

    inner = SafetyPolicy()
    recorded: list[PolicyObservation] = []
    observed = ObservedPolicy(inner, recorded.append)
    decision = observed.evaluate("How should Lipitor be stored?")
    baseline = inner.evaluate("How should Lipitor be stored?")
    assert decision == baseline
    assert decision.disposition == baseline.disposition
    assert len(recorded) == 1
    assert recorded[0].disposition == "answer"
    assert recorded[0].reason == "grounded_answer"
    assert recorded[0].products == ("lipitor",)


@pytest.mark.asyncio
async def test_observed_retriever_is_behavior_neutral_and_records() -> None:
    evidence = (
        _observation_evidence("chunk-aaaa-0001", 1.0),
        _observation_evidence("chunk-aaaa-0002", 0.5),
    )
    inner = FakeRetriever(evidence=evidence)
    recorded: list[RetrievalObservation] = []
    headings = {"chunk-aaaa-0001": ("Storage and Stability",)}

    def enrich(chunk_id: str) -> tuple[str, ...] | None:
        return headings.get(chunk_id)

    observed = ObservedRetriever(inner, recorded.append, enrich)
    result = await observed.retrieve(DISTINCTIVE_QUERY, (Product.LIPITOR,))
    assert result == evidence
    assert recorded[0].products == ("lipitor",)
    ranked = recorded[0].ranked
    assert ranked[0].chunk_id == "chunk-aaaa-0001"
    assert ranked[0].score == 1.0
    assert ranked[0].page_numbers == (22,)
    assert ranked[0].source_revision == REVISION
    assert ranked[0].heading_path == ("Storage and Stability",)
    assert ranked[1].heading_path == ()


@pytest.mark.asyncio
async def test_observed_generator_is_behavior_neutral_and_records() -> None:
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="claim one",
                citations=(Citation(evidence_id="chunk-aaaa-0001", quote="q1"),),
            ),
            GeneratedClaim(
                text="claim two",
                citations=(
                    Citation(evidence_id="chunk-aaaa-0001", quote="q2"),
                    Citation(evidence_id="chunk-aaaa-0002", quote="q3"),
                ),
            ),
        )
    )
    inner = FakeGenerator(answer=answer)
    recorded: list[GenerationObservation] = []
    observed = ObservedGenerator(inner, recorded.append)
    result = await observed.generate(
        DISTINCTIVE_QUERY, (_observation_evidence("chunk-aaaa-0001", 1.0),)
    )
    assert result == answer
    assert recorded[0].claim_count == 2
    assert set(recorded[0].citation_ids) == {"chunk-aaaa-0001", "chunk-aaaa-0002"}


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
