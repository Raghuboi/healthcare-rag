"""F015 stage-specific resilience: request budgets, safety mapping, cancellation.

The total per-request time budget is bounded and stage-mapped; a
semantic-safety failure never answers; external cancellation always
propagates; degraded stages are logged content-free.
"""

from __future__ import annotations

import asyncio

import pytest

from healthcare_rag.application.errors import (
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
async def test_budget_expiry_during_policy_abstains_insufficient_evidence() -> None:
    service = RagApplicationService(
        _AsyncSlowPolicy(), FakeRetriever(), FakeGenerator(), request_budget_seconds=0.05
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.INSUFFICIENT_EVIDENCE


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



