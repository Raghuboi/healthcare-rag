"""Service catch-narrowing contract tests.

Typed operational failures map to existing abstain reasons; unexpected defects
and asyncio.CancelledError propagate.
"""

import asyncio

import pytest

from healthcare_rag.application.errors import (
    GenerationRateLimited,
    GenerationUnavailable,
    RetrievalUnavailable,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.fakes import FakeGenerator, FakeRetriever
from tests.support.fixtures import request


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RetrievalUnavailable("offline")])
async def test_typed_retrieval_failures_abstain_retrieval_unavailable(
    evidence: Evidence, error: Exception
) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,), error), FakeGenerator()
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.RETRIEVAL_UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        GenerationUnavailable("offline"),
        GenerationRateLimited("rate limited"),
    ],
)
async def test_typed_generation_failures_abstain_generation_unavailable(
    evidence: Evidence, error: Exception
) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,)), FakeGenerator(error=error)
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.GENERATION_UNAVAILABLE




@pytest.mark.asyncio
async def test_retriever_cancellation_propagates(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,), asyncio.CancelledError()), FakeGenerator()
    )
    with pytest.raises(asyncio.CancelledError):
        await service.answer(request())


