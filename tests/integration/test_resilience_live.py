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
import json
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
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.ingestion.weaviate_index import (
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateSchemaError,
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
        ["docker", "ps", "-a", "--format", "{{.Names}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    for name in result.stdout.splitlines():
        if f"healthcare-rag-demo-{service}-" in name:
            return name
    raise AssertionError(f"container for demo service {service!r} not found")


def _container_running(name: str) -> bool:
    result = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return name in result.stdout.splitlines()


def _docker(action: str, service: str) -> None:
    """Stop/start one demo container; already-stopped/running are no-ops."""
    name = _container_name(service)
    if action == "stop" and not _container_running(name):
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
                urllib.request.Request("http://127.0.0.1:8080/v1/.well-known/ready"),
                timeout=2,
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
                urllib.request.Request("http://127.0.0.1:8080/v1/.well-known/ready"),
                timeout=2,
            ) as response:
                if response.status == 200:
                    return
        except Exception:  # noqa: S110 — bounded readiness poll: not ready yet
            pass
        time.sleep(2)
    raise AssertionError("weaviate did not become ready in time")


# ---------------------------------------------------------------------------
# Healthy baseline
# ---------------------------------------------------------------------------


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
async def test_stale_index_delete_one_object_fails_closed_and_restores() -> None:
    """Deleting one live object makes a count-pinned open() fail closed."""
    gateway = build_gateway(CONFIG)
    try:
        before = gateway.fetch_all_objects(include_vectors=True)
        victim = before[0]
        victim_count = len(before)
        gateway.delete_objects_by_id([victim.uuid])

        retriever = _build_retriever(expected_object_count=victim_count)
        try:
            retriever.open()
            raise AssertionError("open() must fail closed on a stale object count")
        except WeaviateSchemaError as error:
            assert "object count" in str(error)
        finally:
            retriever.close()

        # Restore the exact object (idempotent UUID upsert) and prove open passes.
        gateway.upsert_objects([victim])
        retriever = _build_retriever(expected_object_count=victim_count)
        try:
            retriever.open()
        finally:
            retriever.close()
    finally:
        gateway.close()


def test_corrupt_manifest_fails_closed_at_composition(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A manifest whose corpus fingerprint disagrees fails closed at bootstrap."""
    import asyncio as _asyncio

    from healthcare_rag.bootstrap import build_weaviate_retriever
    from healthcare_rag.ingestion.weaviate_index import (
        EmbeddingManifest,
        MonographEvidenceSchema,
        WeaviateIndexManifest,
    )
    from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity
    from healthcare_rag.retrieval.profiles import WeaviateHybridRerankedProfileV1
    from healthcare_rag.settings import Settings

    # A structurally valid manifest (self-consistent, canonical schema hash)
    # whose corpus fingerprint deliberately disagrees with the loaded corpus.
    manifest = WeaviateIndexManifest(
        corpus_fingerprint="0" * 64,
        index_fingerprint="1" * 64,
        schema_hash=MonographEvidenceSchema().hash,
        evidence_ids=("e" * 24,),
        object_count=1,
        products={"lipitor": 1},
        embedding=EmbeddingManifest(
            identity=EmbeddingModelIdentity(
                model_id="qwen3-embedding",
                model_revision="c54f2e6e80b2d7b7de06f51cec4959f6b3e03418",
                dimension=1024,
                normalize_embeddings=True,
            ),
            pooling="last_token",
            embedded_field="contextualized",
        ),
        vector_checksum="3" * 64,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.model_dump(mode="json")), encoding="utf-8")

    settings = Settings(weaviate_index_manifest=manifest_path)
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    with pytest.raises(WeaviateIndexError):
        _asyncio.run(
            build_weaviate_retriever(
                settings,
                profile,
                limit=profile.retrieval_limit,
                corpus_fingerprint="f" * 64,
                document_count=1,
            )
        )


# ---------------------------------------------------------------------------
# Stop / restart chaos
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embedding_service_stop_abstains_then_restart_recovers() -> None:
    """Stop the embedding service: queries abstain; restart: recovery."""
    retriever = _build_retriever()
    service = _service(retriever)
    try:
        retriever.open()
        assert isinstance(await _answer(service), Answered)

        _docker("stop", "embedding-service")
        _wait_embedding_down()
        try:
            outcome = await _answer(service)
            assert outcome.disposition is Disposition.ABSTAIN
            assert outcome.reason is ReasonCode.RETRIEVAL_UNAVAILABLE
        finally:
            _docker("start", "embedding-service")
            _wait_embedding_ready()

        outcome = await _answer(service)
        assert isinstance(outcome, Answered)
    finally:
        retriever.close()


@pytest.mark.asyncio
async def test_weaviate_stop_abstains_then_restart_recovers() -> None:
    """Stop Weaviate: queries abstain after bounded retries; restart: recovery."""
    retriever = _build_retriever()
    service = _service(retriever)
    try:
        retriever.open()
        assert isinstance(await _answer(service), Answered)

        _docker("stop", "weaviate")
        _wait_weaviate_down()
        try:
            started = time.monotonic()
            outcome = await _answer(service)
            elapsed = time.monotonic() - started
            assert outcome.disposition is Disposition.ABSTAIN
            assert outcome.reason is ReasonCode.RETRIEVAL_UNAVAILABLE
            # The total request budget (5s) is the bound: the query abstains
            # when the budget expires, never after an unbounded SDK wait
            # (the SDK call can block 60s on a dead connection).
            assert elapsed < 6.0
        finally:
            _docker("start", "weaviate")
            _wait_weaviate_ready()

        outcome = await _answer(service)
        assert isinstance(outcome, Answered)
    finally:
        retriever.close()


@pytest.mark.asyncio
async def test_weaviate_storm_all_requests_abstain_bounded_no_circuit_needed() -> None:
    """Concurrent requests during an outage all abstain inside the budget.

    Evidence for the F015 circuit decision: with bounded retries and the
    total request budget, a concurrent storm is fully absorbed (every
    request abstains, none hangs, no framework-level circuit is needed).
    """
    retriever = _build_retriever()
    service = _service(retriever)
    try:
        retriever.open()
        _docker("stop", "weaviate")
        _wait_weaviate_down()
        try:
            started = time.monotonic()
            outcomes = await asyncio.gather(*(_answer(service) for _ in range(20)))
            elapsed = time.monotonic() - started
            assert len(outcomes) == 20
            assert all(
                outcome.disposition is Disposition.ABSTAIN
                and outcome.reason is ReasonCode.RETRIEVAL_UNAVAILABLE
                for outcome in outcomes
            )
            # Every request completed inside the total budget; the stack
            # absorbed the storm without a circuit breaker.
            assert elapsed < 30.0
        finally:
            _docker("start", "weaviate")
            _wait_weaviate_ready()
        outcome = await _answer(service)
        assert isinstance(outcome, Answered)
    finally:
        retriever.close()


# ---------------------------------------------------------------------------
# Cancellation and MCP disconnect
# ---------------------------------------------------------------------------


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

    retriever.search_hybrid = _parking_search  # type: ignore[method-assign]
    try:
        retriever.open()
        task = asyncio.create_task(_answer(service))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
    finally:
        retriever.search_hybrid = original_search  # type: ignore[method-assign]
        retriever.close()


@pytest.mark.asyncio
async def test_mcp_ask_monograph_cancellation_propagates() -> None:
    """Cancelling an in-flight MCP tool call surfaces CancelledError."""
    from mcp.types import CallToolResult

    from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
    from healthcare_rag.bootstrap import ApplicationRuntime
    from healthcare_rag.settings import Settings

    started = asyncio.Event()
    async with ApplicationRuntime(
        Settings(retrieval_profile="lexical-baseline-v1", semantic_safety_enabled=False)
    ) as runtime:
        server = create_mcp_server(runtime)
        original = runtime.service._retriever.retrieve  # type: ignore[attr-defined]

        async def _parking_retrieve(query: str, products: object) -> object:
            del query, products
            started.set()
            await asyncio.sleep(3600)
            return ()

        runtime.service._retriever.retrieve = _parking_retrieve  # type: ignore[attr-defined]
        try:
            task = asyncio.create_task(
                server.call_tool("ask_monograph", {"query": "How should Lipitor be stored?"})
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert task.cancelled()
            result = await server.call_tool("health", {})
            assert isinstance(result, CallToolResult)
            assert not result.is_error
        finally:
            runtime.service._retriever.retrieve = original  # type: ignore[attr-defined]


def test_health_tool_reports_degraded_stages_during_outage() -> None:
    """The MCP health tool reports the degraded stage during a real outage."""
    from mcp.types import CallToolResult, TextContent

    from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
    from healthcare_rag.bootstrap import ApplicationRuntime
    from healthcare_rag.settings import Settings

    async def _health() -> dict[str, object]:
        async with ApplicationRuntime(
            Settings(retrieval_profile="lexical-baseline-v1", semantic_safety_enabled=False)
        ) as runtime:
            server = create_mcp_server(runtime)
            result = await server.call_tool("health", {})
            assert isinstance(result, CallToolResult)
            content = result.content[0]
            assert isinstance(content, TextContent)
            return json.loads(content.text)

    _docker("stop", "embedding-service")
    _wait_embedding_down()
    try:
        payload = asyncio.run(_health())
        assert "degradation" in payload
        assert isinstance(payload["degradation"], dict)
        assert "embedding" in payload["degradation"]["degraded_stages"]
    finally:
        _docker("start", "embedding-service")
        _wait_embedding_ready()
    payload = asyncio.run(_health())
    assert "embedding" not in payload["degradation"]["degraded_stages"]  # type: ignore[index]
