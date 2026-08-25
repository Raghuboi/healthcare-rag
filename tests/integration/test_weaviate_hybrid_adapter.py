"""Offline contract tests for the Weaviate hybrid retriever adapter: candidate mapping, fail-closed
open, typed failure mapping, and cancellation against fakes (no live stack).
"""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest
from weaviate.exceptions import UnexpectedStatusCodeError, WeaviateInvalidInputError

from healthcare_rag.application.errors import RetrievalUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.retrieval.fingerprints import evidence_uuid
from healthcare_rag.retrieval.indexing import (
    GatewayHit,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateSchemaError,
    WeaviateUnavailableError,
    _translate_sdk_error,
)
from healthcare_rag.retrieval.weaviate import (
    MalformedObjectError,
    WeaviateHybridRetriever,
    _hit_from_gateway,
)
from tests.fixtures import FakeGateway, unit_vector

PRODUCTS = (Product.LIPITOR,)


class FakeEmbedder:
    def __init__(
        self, error: Exception | None = None, block: threading.Event | None = None
    ) -> None:
        self.error, self.block = error, block

    def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        if self.block is not None:
            self.block.wait(timeout=30)
        if self.error is not None:
            raise self.error
        return tuple(tuple(unit_vector(slot=i)) for i in range(len(texts)))


def _retriever(gateway, embedder=None, *, open_retriever=True) -> WeaviateHybridRetriever:
    gateway.created_collections.append("MonographEvidence")
    retriever = WeaviateHybridRetriever(
        config=WeaviateIndexConfig(),
        alpha=0.5,
        gateway=gateway,
        embedder=embedder or FakeEmbedder(),
    )
    if open_retriever:
        retriever.open()
    return retriever


def test_missing_evidence_id_fails_closed() -> None:
    hit = GatewayHit(evidence_uuid(""), {"evidence_id": ""}, 0.7, 0.4, "explain-score")
    with pytest.raises(MalformedObjectError, match="evidence_id"):
        _hit_from_gateway(hit, 1)


def test_open_fails_when_not_ready() -> None:
    retriever = _retriever(FakeGateway(ready=False), open_retriever=False)
    with pytest.raises(WeaviateUnavailableError, match="not ready"):
        retriever.open()


@pytest.mark.asyncio
async def test_gateway_and_embedding_failures_map_to_retrieval_unavailable() -> None:
    gateway = FakeGateway()
    retriever = _retriever(gateway)
    gateway.fail_ready = WeaviateUnavailableError("down")
    with pytest.raises(RetrievalUnavailableError):
        await retriever.retrieve("question", PRODUCTS)
    embedder = FakeEmbedder(error=WeaviateUnavailableError("embedding down"))
    with pytest.raises(RetrievalUnavailableError):
        await _retriever(FakeGateway(), embedder).retrieve("question", PRODUCTS)


@pytest.mark.asyncio
async def test_cancellation_propagates() -> None:
    blocker = threading.Event()
    retriever = _retriever(FakeGateway(), FakeEmbedder(block=blocker))
    task = asyncio.create_task(retriever.retrieve("question", PRODUCTS))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    blocker.set()
    await asyncio.sleep(0.05)


def _status_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("GET", "http://weaviate:8080"))


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        (WeaviateInvalidInputError("bad config"), WeaviateSchemaError),
        (UnexpectedStatusCodeError("down", _status_response(503)), WeaviateUnavailableError),
    ],
)
def test_known_provider_faults_map_to_typed_taxonomy(
    sdk_error: Exception, expected: type[Exception]
) -> None:
    translated = _translate_sdk_error(sdk_error)
    assert isinstance(translated, expected)
    assert isinstance(translated, WeaviateIndexError)
