"""Service catch-narrowing contract tests.

Typed operational failures map to existing abstain reasons; unexpected defects
and asyncio.CancelledError propagate.
"""

import asyncio

import pytest

from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationRateLimited,
    GenerationUnavailable,
    ModelOutputInvalid,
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
async def test_invalid_model_output_abstains_invalid_model_output(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        FakeGenerator(error=ModelOutputInvalid("invalid output")),
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.INVALID_MODEL_OUTPUT


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("defect")])
async def test_unexpected_retriever_defects_propagate(evidence: Evidence, error: Exception) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,), error), FakeGenerator()
    )
    with pytest.raises(type(error)):
        await service.answer(request())


@pytest.mark.asyncio
async def test_retriever_cancellation_propagates(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,), asyncio.CancelledError()), FakeGenerator()
    )
    with pytest.raises(asyncio.CancelledError):
        await service.answer(request())


@pytest.mark.asyncio
async def test_abstain_message_never_contains_query(evidence: Evidence) -> None:
    secret_query = "SECRET_PATIENT_QUERY_TOKEN how should Lipitor be stored"
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,), CorpusUnavailable("corpus unavailable")),
        FakeGenerator(),
    )
    response = await service.answer(request(secret_query))
    assert response.disposition is Disposition.ABSTAIN
    assert secret_query not in response.message
