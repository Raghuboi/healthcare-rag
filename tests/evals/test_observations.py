"""Stage observation wrapper contract tests (Plan 012).

Wrappers must be behavior-neutral (delegate and return exactly what the inner
port returns) and content-safe (never carry raw query text or chunk text).
"""

from __future__ import annotations

import pytest

from evals.observations import (
    GenerationObservation,
    ObservedGenerator,
    ObservedPolicy,
    ObservedRetriever,
    ObservedStore,
    PolicyObservation,
    RerankObservation,
    RetrievalObservation,
    StoreObservation,
)
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.fakes import FakeGenerator, FakeRetriever, RecordingHistory

DISTINCTIVE_QUERY = "ZXYQUERYTOKEN123"
DISTINCTIVE_TEXT = "ZXYEVIDENCETOKEN456"


def _evidence(chunk_id: str, score: float) -> Evidence:
    return Evidence(
        evidence_id=chunk_id,
        product=Product.LIPITOR,
        source_revision="7442c42def042762",
        page_numbers=(22,),
        section="Storage and Stability",
        text=DISTINCTIVE_TEXT + chunk_id,
        score=score,
    )


def test_observed_policy_is_behavior_neutral_and_records() -> None:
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
    evidence = (_evidence("chunk-aaaa-0001", 1.0), _evidence("chunk-aaaa-0002", 0.5))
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
    assert ranked[0].source_revision == "7442c42def042762"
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
    result = await observed.generate(DISTINCTIVE_QUERY, (_evidence("chunk-aaaa-0001", 1.0),))
    assert result == answer
    assert recorded[0].claim_count == 2
    assert set(recorded[0].citation_ids) == {"chunk-aaaa-0001", "chunk-aaaa-0002"}


@pytest.mark.asyncio
async def test_observed_store_is_behavior_neutral_and_records() -> None:
    inner = RecordingHistory()
    recorded: list[StoreObservation] = []
    observed = ObservedStore(inner, recorded.append)
    await observed.remember(DISTINCTIVE_QUERY, "response")
    assert inner.call_log == ((DISTINCTIVE_QUERY, "response"),)
    assert recorded[0].called is True


def test_rerank_observation_defaults_to_not_run() -> None:
    observation = RerankObservation()
    assert observation.applied is False
    assert observation.before is None
    assert observation.after is None


@pytest.mark.asyncio
async def test_observations_never_contain_raw_query_or_text() -> None:
    """Serialized observations must not leak query or chunk content."""
    recorded_policy: list[PolicyObservation] = []
    recorded_retrieval: list[RetrievalObservation] = []
    ObservedPolicy(SafetyPolicy(), recorded_policy.append).evaluate(DISTINCTIVE_QUERY)
    retriever = ObservedRetriever(
        FakeRetriever(evidence=(_evidence("chunk-aaaa-0001", 1.0),)),
        recorded_retrieval.append,
    )
    await retriever.retrieve(DISTINCTIVE_QUERY, (Product.LIPITOR,))
    for observation in (*recorded_policy, *recorded_retrieval):
        dumped = repr(observation)
        assert DISTINCTIVE_QUERY not in dumped
        assert DISTINCTIVE_TEXT not in dumped
