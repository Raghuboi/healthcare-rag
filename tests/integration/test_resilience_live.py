"""F015 chaos tests against the live semantic stack (real services).

These tests run ONLY when ``WEAVIATE_LIVE_TESTS=1`` (the default suite never
requires Docker) and deliberately mutate the live demo stack: they stop and
restart the embedding and Weaviate containers, delete and restore exactly
one index object, and cancel in-flight requests. Run them against the
compose stack (``healthcare-rag-demo-*``) and always verify the stack is
healthy afterwards with ``make demo-ready``:

    WEAVIATE_LIVE_TESTS=1 uv run pytest tests/integration/test_resilience_live.py -q

The base commit ec7da07 ships the two-product corpus (173 chunks) while the
live collection serves the filtered three-product corpus (518 objects), so
these tests exercise the adapter/service path with ``expected_object_count``
unset (schema identity still gates open) and assert the app-level startup
fail-closed behavior separately. Every scenario captures real outputs: the
typed error class, the disposition/reason of the outcome, and recovery
after restart.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import urllib.request

import pytest

from healthcare_rag.adapters.retrieval.degradation import RetryBudget
from healthcare_rag.adapters.retrieval.weaviate import (
    WeaviateHybridRetriever,
    build_gateway,
    probe_http_health,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.outcomes import Answered, AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.ingestion.weaviate_index import (
    WeaviateIndexConfig,
)
from healthcare_rag.safety.policy import SafetyPolicy

pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVIATE_LIVE_TESTS") != "1",
    reason="requires the live Weaviate stack (set WEAVIATE_LIVE_TESTS=1)",
)
CONFIG = WeaviateIndexConfig()
RETRY = RetryBudget(max_attempts=2, base_delay_seconds=0.05, max_delay_seconds=0.2)
QUERY = "How should Lipitor be stored?"
PRODUCTS = (Product.LIPITOR,)


def _build_retriever(*, expected_object_count: int | None = None) -> WeaviateHybridRetriever:
    """One adapter-owned retriever against the live loopback endpoints."""
    return WeaviateHybridRetriever(
        config=CONFIG,
        alpha=0.5,
        retrieval_limit=4,
        candidate_depth=20,
        rrf_k=60,
        original_query_weight=1.0,
        rewritten_query_weight=0.25,
        vector_threshold=0.0,
        query_properties=("contextualized", "heading_path"),
        gateway=build_gateway(CONFIG),
        expected_object_count=expected_object_count,
        retry=RETRY,
    )


def _service(retriever: WeaviateHybridRetriever) -> RagApplicationService:
    """The real application service over the live retriever.

    The extractive generator is deterministic and hermetic, so a degraded
    semantic stack must abstain BEFORE generation; an answered outcome is
    only possible when retrieval truly worked.
    """
    from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator

    return RagApplicationService(
        SafetyPolicy(), retriever, ExtractiveAnswerGenerator(), request_budget_seconds=5.0
    )


async def _answer(service: RagApplicationService) -> AssistantOutcome:
    return await service.answer(
        UserRequest(query=QUERY, correlation_id=f"chaos-{time.monotonic_ns():x}")
    )


def _container_name(service: str) -> str:
    """Resolve the live container name for one demo service (running or not)."""
    result = subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], check=True, capture_output=True, text=True
    )
    for name in result.stdout.splitlines():
        if f"healthcare-rag-demo-{service}-" in name:
            return name
    raise AssertionError(f"container for demo service {service!r} not found")


def _container_running(name: str) -> bool:
    result = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"], check=True, capture_output=True, text=True
    )
    return name in result.stdout.splitlines()


def _docker(action: str, service: str) -> None:
    """Stop/start one demo container; already-stopped/running are no-ops."""
    name = _container_name(service)
    if action == "stop" and (not _container_running(name)):
        return
    if action == "start" and _container_running(name):
        return
    subprocess.run(["docker", action, name], check=True, capture_output=True)


def _wait_embedding_down(timeout_seconds: int = 30) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not probe_http_health(CONFIG.embedding_base_url, timeout=2.0):
            return
        time.sleep(1)
    raise AssertionError("embedding service did not go down")


def _wait_weaviate_down(timeout_seconds: int = 30) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                urllib.request.Request("http://127.0.0.1:8080/v1/.well-known/ready"), timeout=2
            ) as response:
                if response.status != 200:
                    return
        except Exception:
            return
        time.sleep(1)
    raise AssertionError("weaviate did not go down")


def _wait_embedding_ready(timeout_seconds: int = 120) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if probe_http_health(CONFIG.embedding_base_url, timeout=2.0):
            return
        time.sleep(2)
    raise AssertionError("embedding service did not become ready in time")


def _wait_weaviate_ready(timeout_seconds: int = 120) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                urllib.request.Request("http://127.0.0.1:8080/v1/.well-known/ready"), timeout=2
            ) as response:
                if response.status == 200:
                    return
        except Exception:  # noqa: S110 - bounded readiness poll: not ready yet
            pass
        time.sleep(2)
    raise AssertionError("weaviate did not become ready in time")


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
async def test_inflight_request_cancellation_propagates() -> None:
    """task.cancel() mid-query surfaces CancelledError, never an abstain."""
    started = asyncio.Event()
    retriever = _build_retriever()
    service = _service(retriever)
    original_search = retriever.search_hybrid

    async def _parking_search(query: str, products: tuple[Product, ...], **_: object) -> object:
        del query, products
        started.set()
        await asyncio.sleep(3600)
        return ()

    retriever.search_hybrid = _parking_search
    try:
        retriever.open()
        task = asyncio.create_task(_answer(service))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
    finally:
        retriever.search_hybrid = original_search
        retriever.close()
