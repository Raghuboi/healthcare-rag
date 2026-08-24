"""Opt-in live Weaviate failure, recovery, and cancellation contracts."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.degradation import RetryBudget
from healthcare_rag.adapters.retrieval.weaviate import WeaviateBM25Retriever, build_gateway
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.outcomes import Abstained, Answered, AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.ingestion.weaviate_index import WeaviateIndexConfig, load_corpus
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVIATE_LIVE_TESTS") != "1",
    reason="requires the live Weaviate stack (set WEAVIATE_LIVE_TESTS=1)",
)

CONFIG = WeaviateIndexConfig()
_, RECORDS = load_corpus(REPO_ROOT / "data", REPO_ROOT / "data" / "monographs")
EXPECTED_TOTAL = len(RECORDS)
RETRY = RetryBudget(max_attempts=2, base_delay_seconds=0.05, max_delay_seconds=0.2)
QUERY = "How should Lipitor be stored?"


def _build_retriever() -> WeaviateBM25Retriever:
    return WeaviateBM25Retriever(
        config=CONFIG,
        retrieval_limit=4,
        candidate_depth=20,
        gateway=build_gateway(CONFIG),
        expected_object_count=EXPECTED_TOTAL,
        retry=RETRY,
    )


def _service(retriever: WeaviateBM25Retriever) -> RagApplicationService:
    return RagApplicationService(
        SafetyPolicy(), retriever, ExtractiveAnswerGenerator(), request_budget_seconds=5.0
    )


async def _answer(service: RagApplicationService) -> AssistantOutcome:
    return await service.answer(
        UserRequest(query=QUERY, correlation_id=f"live-{time.monotonic_ns():x}")
    )


def _ready() -> bool:
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:8080/v1/.well-known/ready", timeout=2
        ) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_for(expected: bool, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _ready() is expected:
            return
        time.sleep(0.5)
    raise AssertionError(f"Weaviate readiness did not become {expected}")


@pytest.mark.asyncio
async def test_healthy_stack_answers_through_the_service() -> None:
    retriever = _build_retriever()
    try:
        retriever.open()
        outcome = await _answer(_service(retriever))
    finally:
        retriever.close()
    assert isinstance(outcome, Answered)
    assert outcome.reason is ReasonCode.GROUNDED_ANSWER


@pytest.mark.asyncio
async def test_weaviate_down_abstains_and_recovers() -> None:
    retriever = _build_retriever()
    try:
        retriever.open()
        subprocess.run(["docker", "compose", "stop", "weaviate"], check=True)
        _wait_for(False)
        outcome = await _answer(_service(retriever))
        assert isinstance(outcome, Abstained)
        assert outcome.reason is ReasonCode.RETRIEVAL_UNAVAILABLE
    finally:
        retriever.close()
        subprocess.run(["docker", "compose", "start", "weaviate"], check=True)
        _wait_for(True, timeout=120.0)

    recovered = _build_retriever()
    try:
        recovered.open()
        assert isinstance(await _answer(_service(recovered)), Answered)
    finally:
        recovered.close()


@pytest.mark.asyncio
async def test_inflight_request_cancellation_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    retriever = _build_retriever()
    service = _service(retriever)

    async def parking_retrieve(query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        started.set()
        await asyncio.sleep(3600)
        return ()

    monkeypatch.setattr(retriever, "retrieve", parking_retrieve)
    try:
        retriever.open()
        task = asyncio.create_task(_answer(service))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
    finally:
        retriever.close()
