"""Focused runtime-capability tests: plan resolution, adapters, BM25 retriever.

Covers the decoupled auto/reference capability resolver
(:mod:`healthcare_rag.retrieval.capabilities`), the bounded generic HTTP
rerank client, the lazy local FlashRank reranker, and the sparse-only
Weaviate BM25 retriever — the fallback-capable components the composition
root wires from the startup capability plan. All tests are hermetic and
offline: the HTTP client is exercised through a recorded ``urlopen`` fake,
the FlashRank adapter through injected ranker/request seams, and the BM25
retriever through an in-memory gateway (no Docker, no SDK, no model
downloads).
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import Sequence

import pytest

from healthcare_rag.adapters.retrieval import flashrank as flashrank_module
from healthcare_rag.adapters.retrieval.flashrank import (
    FlashRankReranker,
    flashrank_available,
)
from healthcare_rag.adapters.retrieval.reranker_client import HttpRerankClient
from healthcare_rag.adapters.retrieval.weaviate import WeaviateBM25Retriever
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.weaviate_index import (
    GatewayHit,
    MonographEvidenceSchema,
    WeaviateIndexConfig,
)
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity, RerankerModelIdentity
from healthcare_rag.retrieval.capabilities import (
    REASON_EMBEDDING_UNHEALTHY,
    REASON_EXTERNAL_RERANKER_UNHEALTHY,
    REASON_NO_RERANKER_AVAILABLE,
    REASON_PROVIDER_GENERATION_UNCONFIGURED,
    CapabilityProbe,
    CapabilityResolutionError,
    resolve_capability_plan,
)
from healthcare_rag.retrieval.fingerprints import evidence_uuid

PRODUCTS = (Product.LIPITOR,)

EMBEDDING_IDENTITY = EmbeddingModelIdentity(
    model_id="sentence-transformers/all-MiniLM-L6-v2",
    model_revision="0" * 40,
    dimension=384,
    normalize_embeddings=True,
)
RERANKER_IDENTITY = RerankerModelIdentity(
    model_id="Alibaba-NLP/gte-multilingual-reranker-base",
    model_revision="8" * 40,
)


def _probe(**overrides: bool) -> CapabilityProbe:
    """A fully healthy probe; individual tests flip one capability at a time."""
    payload: dict[str, bool] = {
        "embedding_healthy": True,
        "index_compatible": True,
        "external_reranker_configured": True,
        "external_reranker_healthy": True,
        "local_reranker_available": True,
        "provider_generation_configured": True,
    }
    payload.update(overrides)
    if not payload["external_reranker_configured"]:
        payload["external_reranker_healthy"] = False
    return CapabilityProbe(
        **payload,
        embedding_identity=EMBEDDING_IDENTITY,
        reranker_identity=RERANKER_IDENTITY,
        generation_model="gpt-4o-mini",
    )


class TestCapabilityResolution:
    def test_auto_full_plan(self) -> None:
        plan = resolve_capability_plan(_probe(), mode="auto")
        assert plan.mode == "auto"
        assert plan.retrieval == "weaviate-hybrid"
        assert plan.embedding == "enabled"
        assert plan.reranking == "external"
        assert plan.generation == "provider"
        assert plan.degraded == ()
        assert plan.reasons == ()
        assert plan.embedding_identity == EMBEDDING_IDENTITY
        assert plan.reranker_identity == RERANKER_IDENTITY
        assert plan.generation_model == "gpt-4o-mini"

    def test_auto_embedding_fallback_to_bm25(self) -> None:
        plan = resolve_capability_plan(_probe(embedding_healthy=False), mode="auto")
        assert plan.retrieval == "weaviate-bm25"
        assert plan.embedding == "disabled"
        assert plan.degraded == ("embedding", "retrieval")
        assert plan.reasons == (REASON_EMBEDDING_UNHEALTHY, "retrieval-fallback-bm25")

    def test_auto_rerank_fallback_external_to_local(self) -> None:
        plan = resolve_capability_plan(_probe(external_reranker_healthy=False), mode="auto")
        assert plan.reranking == "local"
        assert plan.degraded == ("reranking",)
        assert plan.reasons == (REASON_EXTERNAL_RERANKER_UNHEALTHY,)

    def test_auto_rerank_none_when_nothing_available(self) -> None:
        plan = resolve_capability_plan(
            _probe(external_reranker_configured=False, local_reranker_available=False),
            mode="auto",
        )
        assert plan.reranking == "none"
        assert plan.degraded == ("reranking",)
        assert plan.reasons == (REASON_NO_RERANKER_AVAILABLE,)

    def test_auto_generation_fallback_to_extractive(self) -> None:
        plan = resolve_capability_plan(_probe(provider_generation_configured=False), mode="auto")
        assert plan.generation == "extractive"
        assert plan.degraded == ("generation",)
        assert plan.reasons == (REASON_PROVIDER_GENERATION_UNCONFIGURED,)

    def test_reference_full_plan(self) -> None:
        plan = resolve_capability_plan(_probe(), mode="reference")
        assert plan.mode == "reference"
        assert plan.retrieval == "weaviate-hybrid"
        assert plan.embedding == "enabled"
        assert plan.reranking == "external"
        assert plan.generation == "provider"
        assert plan.degraded == ()
        assert plan.reasons == ()

    def test_reference_fails_closed_on_missing_capabilities(self) -> None:
        cases: list[tuple[dict[str, bool], tuple[str, ...]]] = [
            ({"embedding_healthy": False}, (REASON_EMBEDDING_UNHEALTHY,)),
            ({"index_compatible": False}, ("index-incompatible",)),
            (
                {"external_reranker_healthy": False, "local_reranker_available": False},
                (REASON_EXTERNAL_RERANKER_UNHEALTHY,),
            ),
            (
                {"provider_generation_configured": False},
                (REASON_PROVIDER_GENERATION_UNCONFIGURED,),
            ),
        ]
        for overrides, expected_reasons in cases:
            with pytest.raises(CapabilityResolutionError) as exc:
                resolve_capability_plan(_probe(**overrides), mode="reference")
            assert isinstance(exc.value, ValueError)
            assert set(exc.value.reasons) == set(expected_reasons)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestHttpRerankClient:
    @pytest.mark.asyncio
    async def test_bounded_timeout_single_call_and_typed_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[float] = []

        def recording(request: object, *, timeout: float) -> object:
            seen.append(timeout)
            return _FakeResponse(
                json.dumps([{"index": 0, "score": 0.7}, {"index": 1, "score": 0.3}]).encode("utf-8")
            )

        monkeypatch.setattr(urllib.request, "urlopen", recording)
        client = HttpRerankClient("http://reranker:8002", timeout=2.5)
        assert await client.rerank("storage", ("a" * 24, "b" * 24)) == (0.7, 0.3)
        assert seen == [2.5]

        calls: list[object] = []

        def failing(*args: object, **kwargs: object) -> object:
            calls.append(args)
            raise urllib.error.URLError("down")

        monkeypatch.setattr(urllib.request, "urlopen", failing)
        with pytest.raises(RetrievalUnavailable, match="unreachable"):
            await client.rerank("storage", ("a" * 24, "b" * 24))
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_empty_input_skips_network_and_scores_are_reordered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def exploding(*args: object, **kwargs: object) -> object:
            raise AssertionError("empty input must not reach the network")

        monkeypatch.setattr(urllib.request, "urlopen", exploding)
        client = HttpRerankClient("http://reranker:8002")
        assert await client.rerank("storage", ()) == ()

        def recording(request: object, *, timeout: float) -> object:
            return _FakeResponse(
                json.dumps(
                    [
                        {"index": 2, "score": 0.9},
                        {"index": 0, "score": 0.1},
                        {"index": 1, "score": 0.5},
                    ]
                ).encode("utf-8")
            )

        monkeypatch.setattr(urllib.request, "urlopen", recording)
        assert await client.rerank("storage", ("a" * 24, "b" * 24, "c" * 24)) == (0.1, 0.5, 0.9)


class TestFlashRankReranker:
    @pytest.mark.asyncio
    async def test_maps_scores_to_input_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _FakeRanker:
            def __init__(self) -> None:
                self.calls = 0

            def rerank(self, request: object) -> list[dict[str, object]]:
                self.calls += 1
                return [
                    {"id": 2, "score": 0.9},
                    {"id": 0, "score": 0.1},
                    {"id": 1, "score": 0.5},
                ]

        def request_builder(query: str, passages: list[dict[str, object]]) -> dict[str, object]:
            return {"query": query, "passages": passages}

        ranker = _FakeRanker()
        adapter = FlashRankReranker(ranker=ranker, request_builder=request_builder)
        assert await adapter.rerank("storage", ("a" * 24, "b" * 24, "c" * 24)) == (0.1, 0.5, 0.9)
        assert ranker.calls == 1
        assert await adapter.rerank("storage", ()) == ()
        assert ranker.calls == 1

        created: list[dict[str, object]] = []

        class _RankerFactory:
            def __init__(self, **kwargs: object) -> None:
                created.append(kwargs)

        class _Module:
            Ranker = _RankerFactory

        monkeypatch.setattr(flashrank_module, "_flashrank_module", lambda: _Module())
        loaded = FlashRankReranker()._load_ranker()
        assert isinstance(loaded, _RankerFactory)
        assert created == [
            {"model_name": "ms-marco-TinyBERT-L-2-v2", "max_length": 128}
        ]
        assert flashrank_available()


class TestWeaviateBM25Retriever:
    def test_retrieves_sparse_only_without_embedding(self) -> None:
        class _Gateway:
            def __init__(self) -> None:
                self.searches: list[dict[str, object]] = []
                self.closed = False

            def is_ready(self) -> bool:
                return True

            def collection_exists(self, name: str) -> bool:
                return True

            def collection_config(self, name: str) -> dict[str, object]:
                return MonographEvidenceSchema().canonical_payload()

            def count_objects(self) -> int:
                return 1

            def bm25_search(
                self,
                *,
                query: str,
                limit: int,
                products: Sequence[Product],
                query_properties: Sequence[str],
            ) -> tuple[GatewayHit, ...]:
                self.searches.append(
                    {
                        "query": query,
                        "limit": limit,
                        "products": tuple(products),
                        "query_properties": tuple(query_properties),
                    }
                )
                return (
                    GatewayHit(
                        uuid=evidence_uuid("a" * 24),
                        properties={
                            "evidence_id": "a" * 24,
                            "product": "lipitor",
                            "source_sha256": "0" * 64,
                            "source_revision": "r" * 16,
                            "page_numbers": [3],
                            "heading_path": "storage",
                            "section": "storage",
                            "chunk_text": "Store Lipitor at room temperature.",
                            "contextualized": "Lipitor storage: store at room temperature.",
                        },
                        score=8.0,
                        distance=None,
                        explain="bm25-explain",
                    ),
                )

            def close(self) -> None:
                self.closed = True

        gateway = _Gateway()
        retriever = WeaviateBM25Retriever(
            config=WeaviateIndexConfig(embedding_base_url="http://127.0.0.1:8001"),
            gateway=gateway,
            expected_object_count=1,
            retrieval_limit=2,
        )
        retriever.open()
        evidence = asyncio.run(retriever.retrieve("storage temperature", PRODUCTS))
        assert [item.evidence_id for item in evidence] == ["a" * 24]
        assert len(gateway.searches) == 1
        search = gateway.searches[0]
        assert search["query"] == "storage temperature"
        assert search["limit"] == 20
        assert search["products"] == PRODUCTS
        assert search["query_properties"] == ("contextualized", "heading_path")
        assert "vector" not in search and "alpha" not in search

        retriever.close()
        assert gateway.closed

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self) -> None:
        class _CancellingGateway:
            def is_ready(self) -> bool:
                return True

            def collection_exists(self, name: str) -> bool:
                return True

            def collection_config(self, name: str) -> dict[str, object]:
                return MonographEvidenceSchema().canonical_payload()

            def count_objects(self) -> int:
                return 1

            def bm25_search(self, **kwargs: object) -> tuple[GatewayHit, ...]:
                raise asyncio.CancelledError()

            def close(self) -> None:
                return None

        retriever = WeaviateBM25Retriever(
            config=WeaviateIndexConfig(embedding_base_url="http://127.0.0.1:8001"),
            gateway=_CancellingGateway(),
            expected_object_count=1,
        )
        with pytest.raises(asyncio.CancelledError):
            await retriever.retrieve("storage", PRODUCTS)
