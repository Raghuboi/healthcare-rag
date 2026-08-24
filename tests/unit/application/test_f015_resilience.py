"""F015 stage-specific resilience: request budgets, safety mapping, cancellation.

The total per-request time budget is bounded and stage-mapped; a
semantic-safety failure never answers; external cancellation always
propagates; degraded stages are logged content-free.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from healthcare_rag.application.errors import (
    EmbeddingUnavailable,
    RetrievalUnavailable,
    SemanticSafetyUnavailable,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.fakes import FakeGenerator, FakeRetriever
from tests.support.fixtures import request


class _BlockingRetriever:
    """Retriever that parks far longer than any injected budget."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        await asyncio.sleep(3600)
        return ()


class _BlockingGenerator:
    """Generator that parks far longer than any injected budget."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        del query, evidence
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


class _AsyncSlowPolicy:
    """Async policy port that parks far longer than any injected budget."""

    async def evaluate(self, query: str) -> PolicyDecision:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


class _FailingSafetyPolicy:
    """Policy port that raises the typed semantic-safety failure."""

    def evaluate(self, query: str) -> PolicyDecision:
        del query
        raise SemanticSafetyUnavailable("safety service unavailable")


@pytest.mark.asyncio
async def test_budget_expiry_during_retrieval_abstains_retrieval_unavailable() -> None:
    service = RagApplicationService(
        SafetyPolicy(), _BlockingRetriever(), FakeGenerator(), request_budget_seconds=0.05
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.RETRIEVAL_UNAVAILABLE


@pytest.mark.asyncio
async def test_budget_expiry_during_generation_abstains_generation_unavailable(
    evidence: Evidence,
) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        _BlockingGenerator(),
        request_budget_seconds=0.05,
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.GENERATION_UNAVAILABLE


@pytest.mark.asyncio
async def test_budget_expiry_during_policy_abstains_insufficient_evidence() -> None:
    service = RagApplicationService(
        _AsyncSlowPolicy(),
        FakeRetriever(),
        FakeGenerator(),
        request_budget_seconds=0.05,
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.INSUFFICIENT_EVIDENCE


@pytest.mark.asyncio
async def test_budget_expiry_never_reaches_generation(
    evidence: Evidence,
) -> None:
    generator = FakeGenerator()
    service = RagApplicationService(
        SafetyPolicy(),
        _BlockingRetriever(),
        generator,
        request_budget_seconds=0.05,
    )
    await service.answer(request())
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_external_cancellation_propagates_through_budget_wrapper() -> None:
    """task.cancel() must surface CancelledError, never a TimeoutError abstain."""
    started = asyncio.Event()

    class _ParkingRetriever:
        async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
            del query, products
            started.set()
            await asyncio.sleep(3600)
            return ()

    service = RagApplicationService(
        SafetyPolicy(), _ParkingRetriever(), FakeGenerator(), request_budget_seconds=30.0
    )
    task = asyncio.create_task(service.answer(request()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled()


@pytest.mark.asyncio
async def test_concurrent_requests_keep_their_own_stage_reasons(evidence: Evidence) -> None:
    """Two simultaneous requests blocked in different stages each abstain
    with their OWN stage's reason (request-local stage tracking).

    This is the concurrency regression the shared ``self._stage`` design
    would fail: request A timing out in retrieval must report
    RETRIEVAL_UNAVAILABLE even while request B is blocked in generation.
    """
    retrieval_service = RagApplicationService(
        SafetyPolicy(), _BlockingRetriever(), FakeGenerator(), request_budget_seconds=0.2
    )
    generation_service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,)), _BlockingGenerator(), request_budget_seconds=0.2
    )
    retrieval_task = asyncio.create_task(retrieval_service.answer(request()))
    generation_task = asyncio.create_task(generation_service.answer(request()))
    retrieval_response, generation_response = await asyncio.gather(
        retrieval_task, generation_task
    )
    assert retrieval_response.reason is ReasonCode.RETRIEVAL_UNAVAILABLE
    assert generation_response.reason is ReasonCode.GENERATION_UNAVAILABLE


@pytest.mark.asyncio
async def test_semantic_safety_failure_never_answers_and_skips_retrieval(
    evidence: Evidence,
) -> None:
    retriever = FakeRetriever((evidence,))
    generator = FakeGenerator()
    service = RagApplicationService(_FailingSafetyPolicy(), retriever, generator)
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.INSUFFICIENT_EVIDENCE
    assert retriever.calls == 0
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_embedding_failure_abstains_retrieval_unavailable(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,), EmbeddingUnavailable("embedding service down")),
        FakeGenerator(),
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.RETRIEVAL_UNAVAILABLE


@pytest.mark.asyncio
async def test_no_budget_keeps_unbounded_service_behavior(evidence: Evidence) -> None:
    """request_budget_seconds=None (the eval harness default) changes nothing."""
    service = RagApplicationService(SafetyPolicy(), FakeRetriever((evidence,)), FakeGenerator())
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN  # FakeGenerator raises by default
    assert response.reason is ReasonCode.GENERATION_UNAVAILABLE


@pytest.mark.asyncio
async def test_degraded_stage_log_is_content_free(
    evidence: Evidence, caplog: pytest.LogCaptureFixture
) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,), RetrievalUnavailable("offline")),
        FakeGenerator(),
    )
    with caplog.at_level(logging.WARNING, logger="healthcare_rag.application"):
        await service.answer(request("SECRET_QUERY_TOKEN how should Lipitor be stored"))
    joined = "\n".join(record.message for record in caplog.records)
    assert "request_degraded" in joined
    assert "stage=retrieval" in joined
    assert "failure=RetrievalUnavailable" in joined
    assert "SECRET_QUERY_TOKEN" not in joined
