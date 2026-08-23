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
import math
import threading
from typing import Any

import pytest

from healthcare_rag.adapters.retrieval.weaviate import (
    BM25F_PROPERTIES,
    HybridHit,
    MalformedObjectError,
    TEIEmbeddingClient,
    WeaviateHybridRetriever,
    _hit_from_gateway,
    normalize_hybrid_score,
    to_candidate,
    to_evidence,
)
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    GatewayHit,
    MonographEvidenceSchema,
    WeaviateIndexConfig,
    WeaviateSchemaError,
    WeaviateUnavailableError,
    evidence_uuid,
)
from healthcare_rag.retrieval.candidates import CandidateHit
from tests.contract.adapters.retrieval.test_weaviate_index_contract import (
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


class TestNormalizeHybridScore:
    def test_in_range_passthrough(self) -> None:
        assert normalize_hybrid_score(0.0) == 0.0
        assert normalize_hybrid_score(0.7) == 0.7
        assert normalize_hybrid_score(1.0) == 1.0

    def test_larger_scores_bounded(self) -> None:
        assert normalize_hybrid_score(2.0) == pytest.approx(1 / 3)
        assert 0 < normalize_hybrid_score(100.0) < 1

    def test_negative_clamps_to_zero(self) -> None:
        assert normalize_hybrid_score(-0.5) == 0.0

    def test_non_finite_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="finite"):
            normalize_hybrid_score(float("nan"))
        with pytest.raises(MalformedObjectError, match="finite"):
            normalize_hybrid_score(float("inf"))


class TestHitMapping:
    def test_gateway_hit_to_typed_hit(self) -> None:
        mapped = _hit_from_gateway(hit(), rank=1)
        assert isinstance(mapped, HybridHit)
        assert mapped.evidence_id == "a" * 24
        assert mapped.product is Product.LIPITOR
        assert mapped.page_numbers == (48,)
        assert mapped.heading_path == ("HOW TO STORE IT",)
        assert mapped.section == "HOW TO STORE IT"
        assert mapped.source_rank == 1
        assert mapped.raw_score == 0.7
        assert mapped.normalized_score == 0.7
        assert mapped.explain == "explain-score"

    def test_empty_heading_and_pages(self) -> None:
        mapped = _hit_from_gateway(hit(heading="", pages=(), section=""), rank=1)
        assert mapped.heading_path == ()
        assert mapped.page_numbers == ()
        assert mapped.section is None

    def test_missing_evidence_id_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="evidence_id"):
            _hit_from_gateway(hit(evidence_id=""), rank=1)

    def test_missing_product_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="product"):
            _hit_from_gateway(hit(product=""), rank=1)

    def test_missing_text_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="chunk text"):
            _hit_from_gateway(hit(text=""), rank=1)

    def test_missing_revision_fails_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="source revision"):
            _hit_from_gateway(hit(revision=""), rank=1)

    def test_malformed_pages_fail_closed(self) -> None:
        with pytest.raises(MalformedObjectError, match="page numbers"):
            _hit_from_gateway(hit(pages=("not-a-page",)), rank=1)
        with pytest.raises(MalformedObjectError, match="page numbers"):
            _hit_from_gateway(hit(pages=("1", "oops")), rank=1)

    def test_to_candidate_and_to_evidence(self) -> None:
        mapped = _hit_from_gateway(hit(score=2.0), rank=1)
        candidate = to_candidate(mapped)
        assert isinstance(candidate, CandidateHit)
        assert candidate.source == "hybrid"
        assert candidate.source_rank == 1
        assert candidate.raw_score == 2.0
        assert 0 <= candidate.normalized_score <= 1
        evidence = to_evidence(mapped)
        assert evidence.evidence_id == mapped.evidence_id
        assert evidence.product is Product.LIPITOR
        assert evidence.text == mapped.text
        assert evidence.score == 2.0
        assert evidence.section == "HOW TO STORE IT"

    def test_hybrid_hit_rejects_out_of_range_normalized(self) -> None:
        with pytest.raises(ValueError, match="normalized_score"):
            HybridHit(
                evidence_id="a" * 24,
                product=Product.LIPITOR,
                source_sha256="7" * 64,
                source_revision="7442c42def042762",
                text="x",
                source_rank=1,
                raw_score=1.0,
                normalized_score=1.5,
            )


class TestRetrieverValidation:
    def _retriever(self, **kwargs: object) -> WeaviateHybridRetriever:
        config = WeaviateIndexConfig()
        alpha = kwargs.pop("alpha", 0.5)
        return WeaviateHybridRetriever(config=config, alpha=alpha, **kwargs)

    def test_alpha_must_be_bounded(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            self._retriever(alpha=1.5)
        with pytest.raises(ValueError, match="alpha"):
            self._retriever(alpha=-0.1)
        with pytest.raises(ValueError, match="alpha"):
            self._retriever(alpha=float("nan"))

    def test_limit_ladder(self) -> None:
        with pytest.raises(ValueError, match="retrieval_limit"):
            self._retriever(retrieval_limit=0)
        with pytest.raises(ValueError, match="retrieval_limit"):
            self._retriever(retrieval_limit=30, candidate_depth=20)

    def test_weights_positive_finite(self) -> None:
        with pytest.raises(ValueError, match="weights"):
            self._retriever(original_query_weight=0.0)
        with pytest.raises(ValueError, match="weights"):
            self._retriever(rewritten_query_weight=float("inf"))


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

    def test_open_fails_when_collection_missing(self) -> None:
        with pytest.raises(WeaviateSchemaError, match="does not exist"):
            self._retriever(FakeGateway()).open()

    def test_open_fails_on_schema_mismatch(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        payload = MonographEvidenceSchema().canonical_payload()
        payload["vector_config"]["monograph"]["distance"] = "l2"
        gateway.server_config = payload
        with pytest.raises(WeaviateSchemaError, match="does not match"):
            self._retriever(gateway).open()

    def test_open_fails_on_count_mismatch(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        with pytest.raises(WeaviateSchemaError, match="object count"):
            self._retriever(gateway, expected_object_count=173).open()

    def test_open_succeeds_on_healthy_index(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        retriever = self._retriever(gateway)
        retriever.open()
        retriever.close()
        assert gateway.closed is True


class TestRetrieve:
    @pytest.mark.asyncio
    async def test_single_search_maps_to_evidence(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        gateway.search_results = [hit(score=0.8), hit(evidence_id="b" * 24, score=0.6)]
        seen: list[float] = []
        original_hybrid = gateway.hybrid_search

        def recording_hybrid(**kwargs: object) -> tuple[Any, ...]:
            seen.append(float(kwargs["alpha"]))
            assert kwargs["query_properties"] == BM25F_PROPERTIES
            return original_hybrid(**kwargs)

        gateway.hybrid_search = recording_hybrid
        embedder = FakeEmbedder()
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            retrieval_limit=4,
            gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
            embedder=embedder,  # type: ignore[arg-type] - protocol duck-typing
        )
        retriever.open()
        evidence = await retriever.retrieve("At what temperature is atorvastatin kept?", PRODUCTS)
        assert len(evidence) == 2
        assert evidence[0].evidence_id == "a" * 24
        assert evidence[0].product is Product.LIPITOR
        assert evidence[0].score == 0.8
        assert seen == [0.5]
        assert embedder.embedded == [("At what temperature is atorvastatin kept?",)]

    @pytest.mark.asyncio
    async def test_empty_products_short_circuits(self) -> None:
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=FakeGateway(),
            embedder=FakeEmbedder(),
        )
        assert await retriever.retrieve("any query", ()) == ()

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
    async def test_retrieval_limit_applied(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        gateway.search_results = [hit(score=0.9 - i * 0.1) for i in range(5)]
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            retrieval_limit=2,
            gateway=gateway,
            embedder=FakeEmbedder(),
        )
        retriever.open()
        evidence = await retriever.retrieve("question", PRODUCTS)
        assert len(evidence) == 2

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

    @pytest.mark.asyncio
    async def test_search_hybrid_exposes_diagnostics(self) -> None:
        gateway = FakeGateway()
        gateway.created_collections.append("MonographEvidence")
        gateway.search_results = [hit(score=0.75, explain="bm25:0.5 vector:0.25")]
        retriever = WeaviateHybridRetriever(
            config=WeaviateIndexConfig(),
            alpha=0.5,
            gateway=gateway,
            embedder=FakeEmbedder(),
        )
        retriever.open()
        hits = await retriever.search_hybrid("question", PRODUCTS)
        assert len(hits) == 1
        assert hits[0].explain == "bm25:0.5 vector:0.25"
        assert hits[0].raw_score == 0.75
        assert math.isfinite(hits[0].raw_score)
        assert 0 <= hits[0].normalized_score <= 1


class TestTEIEmbeddingClient:
    @pytest.mark.asyncio
    async def test_async_client_wraps_sync_embedder(self) -> None:
        embedder = FakeEmbedder()
        client = TEIEmbeddingClient(embedder)  # type: ignore[arg-type] - duck-typed fake
        vectors = await client.embed(("one", "two"))
        assert len(vectors) == 2
        assert len(vectors[0]) == EMBEDDING_DIMENSION
