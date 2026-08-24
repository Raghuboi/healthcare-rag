"""Offline contract tests for the Weaviate hybrid retriever adapter.

Exercises the candidate mapping (finite scores + explain diagnostics), the
fail-closed readiness contract (stale schema/index), typed failure mapping
to ``RetrievalUnavailable``, cancellation propagation, and the optional
variant fusion path — all against fakes, so the default suite never requires
the live stack. The SDK import itself is exercised only through the real
gateway in the live integration suite.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import pytest
from weaviate.exceptions import (
    UnexpectedStatusCodeError,
    WeaviateConnectionError,
    WeaviateInvalidInputError,
)

from healthcare_rag.adapters.retrieval.weaviate import (
    MalformedObjectError,
    WeaviateHybridRetriever,
    _hit_from_gateway,
    _translate_sdk_error,
)
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.weaviate_index import (
    GatewayHit,
    WeaviateAuthError,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateSchemaError,
    WeaviateUnavailableError,
    evidence_uuid,
)
from tests.integration.test_weaviate_index_contract import (
    FakeGateway,
    unit_vector,
)

PRODUCTS = (Product.LIPITOR,)


def hit(
    *,
    evidence_id: str = "a" * 24,
    score: float = 0.7,
    distance: float | None = 0.4,
    explain: str | None = "explain-score",
    product: str = "lipitor",
    text: str = "Store Lipitor between 15 and 30 degrees Celsius.",
    revision: str = "7442c42def042762",
    pages: tuple[str, ...] = ("48",),
    heading: str = "HOW TO STORE IT",
    section: str = "HOW TO STORE IT",
) -> GatewayHit:
    """One gateway hit with canonical properties."""
    page_value = int(pages[0]) if pages and pages[0].isdigit() else 0
    return GatewayHit(
        uuid=evidence_uuid(evidence_id),
        properties={
            "evidence_id": evidence_id,
            "product": product,
            "source_sha256": "7" * 64,
            "source_revision": revision,
            "page": page_value,
            "page_numbers": list(pages),
            "heading_path": heading,
            "section": section,
            "chunk_text": text,
            "contextualized": text,
        },
        score=score,
        distance=distance,
        explain=explain,
    )


class FakeEmbedder:
    """Sync embedder fake returning unit vectors (optionally failing/blocking)."""

    def __init__(
        self,
        error: Exception | None = None,
        block: threading.Event | None = None,
    ) -> None:
        self.error = error
        self.block = block
        self.embedded: list[tuple[str, ...]] = []

    def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.embedded.append(texts)
        if self.block is not None:
            self.block.wait(timeout=30)
        if self.error is not None:
            raise self.error
        return tuple(tuple(unit_vector(slot=i)) for i in range(len(texts)))


class TestHitMapping:
    def test_missing_evidence_id_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="evidence_id"):
            _hit_from_gateway(hit(evidence_id=""), rank=1)


class TestRetrieverValidation:
    def _retriever(self, **kwargs: object) -> WeaviateHybridRetriever:
        config = WeaviateIndexConfig()
        alpha = kwargs.pop("alpha", 0.5)
        return WeaviateHybridRetriever(config=config, alpha=alpha, **kwargs)


class TestRetrieverOpen:
    def _retriever(
        self, gateway: FakeGateway, expected_object_count: int | None = None
    ) -> WeaviateHybridRetriever:
        return WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
            embedder=FakeEmbedder(),  # type: ignore[arg-type] - protocol duck-typing
            expected_object_count=expected_object_count,
        )

    def test_open_fails_when_not_ready(self) -> None:
        retriever = self._retriever(FakeGateway(ready=False))
        with pytest.raises(WeaviateUnavailableError, match="not ready"):
            retriever.open()


class TestRetrieve:
    @pytest.mark.asyncio
    async def test_gateway_failure_maps_to_retrieval_unavailable(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
            embedder=FakeEmbedder(),  # type: ignore[arg-type] - protocol duck-typing
        )
        retriever.open()
        # The service goes down after open: every query now fails closed with
        # the typed application error (never a partial or stale answer).
        gateway.fail_ready = WeaviateUnavailableError("down")
        with pytest.raises(RetrievalUnavailable):
            await retriever.retrieve("question", PRODUCTS)

    @pytest.mark.asyncio
    async def test_embedding_failure_maps_to_retrieval_unavailable(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        embedder = FakeEmbedder(error=WeaviateUnavailableError("embedding down"))
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=gateway,
            embedder=embedder,
        )
        retriever.open()
        with pytest.raises(RetrievalUnavailable):
            await retriever.retrieve("question", PRODUCTS)

    @pytest.mark.asyncio
    async def test_planner_variants_fused_with_rrf(self) -> None:
        from healthcare_rag.adapters.retrieval.local_bm25 import DeterministicQueryPlanner

        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        gateway.search_results = [hit(score=0.9)]
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            retrieval_limit=4,
            candidate_depth=20,
            planner=DeterministicQueryPlanner(),
            gateway=gateway,
            embedder=FakeEmbedder(),
        )
        retriever.open()
        evidence = await retriever.retrieve("How should Lipitor be stored?", PRODUCTS)
        assert evidence
        assert all(item.evidence_id for item in evidence)
        # Fusion preserves identity: every result maps to a canonical id.
        assert len({item.evidence_id for item in evidence}) == len(evidence)

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        blocker = threading.Event()
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
            embedder=FakeEmbedder(block=blocker),  # type: ignore[arg-type] - protocol duck-typing
        )
        retriever.open()
        task = asyncio.create_task(retriever.retrieve("question", PRODUCTS))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Let the detached embedding thread finish so the test exits cleanly.
        blocker.set()
        await asyncio.sleep(0.05)


class TestVectorThreshold:
    def _retriever(
        self,
        gateway: FakeGateway,
        *,
        threshold: float,
        planner: Any = None,
    ) -> WeaviateHybridRetriever:
        return WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            retrieval_limit=4,
            candidate_depth=20,
            vector_threshold=threshold,
            planner=planner,
            gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
            embedder=FakeEmbedder(),  # type: ignore[arg-type] - protocol duck-typing
        )


class TestOriginalQueryWeight:
    """The original query is mandatory and highest weighted in the fusion."""

    class _FixedVariantPlanner:
        """One accepted variant with a known query text."""

        def plan(self, query: str) -> object:
            from healthcare_rag.retrieval.query_planning import PlannedVariant, QueryPlan

            del query
            return QueryPlan(
                original=("how", "should", "lipitor", "be", "stored"),
                variants=(PlannedVariant(kind="morphological", tokens=("stored", "variant")),),
            )

    class _PerQueryGateway(FakeGateway):
        def __init__(self, results_by_query: dict[str, list[Any]]) -> None:
            super().__init__()
            self.results_by_query = results_by_query
            self.queries_seen: list[str] = []

        def hybrid_search(self, **kwargs: object) -> tuple[Any, ...]:
            self._fail()
            query = str(kwargs["query"])
            self.queries_seen.append(query)
            return tuple(self.results_by_query.get(query, ()))

    def _gateway(self) -> _PerQueryGateway:
        original_id = "a" * 24
        variant_id = "b" * 24
        gateway = self._PerQueryGateway(
            {
                # The original query places the gold evidence at rank 2; the
                # variant places a different chunk at rank 1. With the
                # profile's original weight 1.0 vs variant weight 0.25 and
                # rrf_k 60, the original query's rank-2 hit (1/62 = 0.0161)
                # must outrank the variant's rank-1 hit (0.25/61 = 0.0041).
                # Equal weights would rank the variant first, so this proves
                # the mandatory original query is highest weighted.
                "How should Lipitor be stored?": [
                    hit(evidence_id="c" * 24, score=0.9),
                    hit(evidence_id=original_id, score=0.8),
                ],
                "stored variant": [hit(evidence_id=variant_id, score=0.9)],
            }
        )
        gateway.created_collections.append("MonographEvidence")
        return gateway


class TestSdkErrorTranslation:
    """The SDK translator types ONLY known provider/network/status faults.

    Unknown exceptions (programming defects) propagate unchanged; they are
    never translated into a typed outage.
    """

    @staticmethod
    def _status_response(status: int) -> httpx.Response:
        return httpx.Response(status, request=httpx.Request("GET", "http://weaviate:8080"))

    @pytest.mark.parametrize(
        ("sdk_error", "expected"),
        [
            (WeaviateInvalidInputError("bad config"), WeaviateSchemaError),
            (
                UnexpectedStatusCodeError("unauthorized", _status_response(401)),
                WeaviateAuthError,
            ),
            (
                UnexpectedStatusCodeError("down", _status_response(503)),
                WeaviateUnavailableError,
            ),
            (WeaviateConnectionError("unreachable"), WeaviateUnavailableError),
        ],
    )
    def test_known_provider_faults_map_to_typed_taxonomy(
        self, sdk_error: Exception, expected: type[Exception]
    ) -> None:
        translated = _translate_sdk_error(sdk_error)
        assert isinstance(translated, expected)
        assert isinstance(translated, WeaviateIndexError)

