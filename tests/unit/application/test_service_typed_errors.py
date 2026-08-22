"""Service catch-narrowing contract tests (Plan 004).

Typed operational failures map to existing abstain reasons; unexpected defects
and asyncio.CancelledError propagate; history only swallows StoreUnavailable.
"""

import asyncio
import logging

import pytest

from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationRateLimited,
    GenerationTimedOut,
    GenerationUnavailable,
    ModelOutputInvalid,
    ProviderAuthenticationError,
    RetrievalUnavailable,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.fakes import DefectHistory, FakeGenerator, FakeRetriever, StoreUnavailableHistory


@pytest.fixture
def evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-12345678",
        product=Product.LIPITOR,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Storage",
        text="Store Lipitor between 15 and 30 degrees Celsius.",
        score=1.0,
    )


def request(query: str = "How should Lipitor be stored?") -> UserRequest:
    return UserRequest(query=query, correlation_id="test-correlation")


def _valid_answer(evidence: Evidence) -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="The monograph says between 15 and 30 degrees Celsius.",
                citations=(
                    Citation(
                        evidence_id=evidence.evidence_id,
                        quote="between 15 and 30 degrees Celsius",
                    ),
                ),
            ),
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [CorpusUnavailable("corpus unavailable"), RetrievalUnavailable("offline")]
)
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
        GenerationTimedOut("timed out"),
        GenerationRateLimited("rate limited"),
        ProviderAuthenticationError("authentication failed"),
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
async def test_invalid_model_output_abstains_invalid_model_output(
    evidence: Evidence,
) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        FakeGenerator(error=ModelOutputInvalid("invalid output")),
    )
    response = await service.answer(request())
    assert response.disposition is Disposition.ABSTAIN
    assert response.reason is ReasonCode.INVALID_MODEL_OUTPUT


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("defect"), TypeError("defect")])
async def test_unexpected_retriever_defects_propagate(evidence: Evidence, error: Exception) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,), error), FakeGenerator()
    )
    with pytest.raises(type(error)):
        await service.answer(request())


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("defect"), TypeError("defect")])
async def test_unexpected_generator_defects_propagate(evidence: Evidence, error: Exception) -> None:
    service = RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,)), FakeGenerator(error=error)
    )
    with pytest.raises(type(error)):
        await service.answer(request())


@pytest.mark.asyncio
async def test_retriever_cancellation_propagates(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,), asyncio.CancelledError()),
        FakeGenerator(),
    )
    with pytest.raises(asyncio.CancelledError):
        await service.answer(request())


@pytest.mark.asyncio
async def test_generator_cancellation_propagates(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        FakeGenerator(error=asyncio.CancelledError()),
    )
    with pytest.raises(asyncio.CancelledError):
        await service.answer(request())


@pytest.mark.asyncio
async def test_store_unavailable_history_does_not_hide_safe_response(
    evidence: Evidence, caplog: pytest.LogCaptureFixture
) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        FakeGenerator(_valid_answer(evidence)),
        StoreUnavailableHistory(),
    )
    with caplog.at_level(logging.WARNING, logger="healthcare_rag.application"):
        response = await service.answer(request())
    assert response.disposition is Disposition.ANSWER
    assert "test-correlation" in caplog.text
    assert "How should Lipitor be stored?" not in caplog.text


@pytest.mark.asyncio
async def test_history_defect_propagates(evidence: Evidence) -> None:
    service = RagApplicationService(
        SafetyPolicy(),
        FakeRetriever((evidence,)),
        FakeGenerator(_valid_answer(evidence)),
        DefectHistory(),
    )
    with pytest.raises(RuntimeError):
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
