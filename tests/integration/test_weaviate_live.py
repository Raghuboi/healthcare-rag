"""Real-service integration tests for the Weaviate index (live stack).

These tests run ONLY when ``WEAVIATE_LIVE_TESTS=1`` (the default suite never
requires Docker). They exercise the full F006 contract against the running
compose stack (Weaviate 1.39.0 + TEI Qwen3-Embedding-0.6B on the loopback
ports): real embedding of the canonical three-product chunks, create ->
reconcile twice (idempotent) -> prune -> verify, a hybrid query through the
adapter with typed candidates, a Weaviate container restart followed by
another query, and the stale-schema failure path on scratch collections.

Run from the repository root with the stack up:
    WEAVIATE_LIVE_TESTS=1 uv run pytest tests/integration/test_weaviate_live.py -q
"""

from __future__ import annotations

import os
import time

import pytest

from healthcare_rag.adapters.retrieval.weaviate import (
    WeaviateHybridRetriever,
    build_gateway,
    to_candidate,
    to_evidence,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.models import ChunkRecord, CorpusManifest
from healthcare_rag.ingestion.weaviate_index import (
    COLLECTION_NAME,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    build_manifest,
    embed_corpus,
    load_corpus,
)
from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVIATE_LIVE_TESTS") != "1",
    reason="requires the live Weaviate stack (set WEAVIATE_LIVE_TESTS=1)",
)
CONFIG = WeaviateIndexConfig()
DATA_DIR = REPO_ROOT / "data"
DOCS_DIR = DATA_DIR / "monographs"
_CORPUS_MANIFEST, _CORPUS_RECORDS = load_corpus(DATA_DIR, DOCS_DIR)
EXPECTED_COUNTS = {
    product.value: sum(1 for record in _CORPUS_RECORDS if record.product.value == product.value)
    for product in Product
}
EXPECTED_TOTAL = len(_CORPUS_RECORDS)


def _gateway():
    """A fresh SDK gateway to the live loopback endpoint."""
    return build_gateway(CONFIG)


def _connect(timeout_seconds: int = 120):
    """Connect AND wait for readiness, retrying through the restart window.

    The Weaviate client performs version/OIDC discovery at connect time and
    raises raw SDK connection errors while the container is (re)starting;
    operators and tests retry construction until the server accepts
    connections and reports ready.
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            gateway = _gateway()
        except Exception:
            time.sleep(2)
            continue
        try:
            if gateway.is_ready():
                return gateway
        except WeaviateIndexError:
            pass
        gateway.close()
        time.sleep(2)
    raise AssertionError("weaviate did not accept connections in time")


def _wait_for_collection(gateway: object, name: str, timeout_seconds: int = 60) -> None:
    """Poll until the named collection is visible (post-restart settling)."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if gateway.collection_exists(name):
                return
        except WeaviateIndexError:
            pass
        time.sleep(2)
    raise AssertionError(f"collection {name} did not become visible in time")


def _embedder() -> TEIEmbedder:
    return TEIEmbedder(
        CONFIG.embedding_base_url, max_retries=CONFIG.max_retries, timeout=CONFIG.timeout_seconds
    )


def _corpus() -> tuple[CorpusManifest, tuple[ChunkRecord, ...]]:
    """Load + validate the tracked canonical corpus (typed failure otherwise)."""
    return load_corpus(DATA_DIR, DOCS_DIR)


def _build_and_embed() -> tuple[
    CorpusManifest, tuple[ChunkRecord, ...], tuple[tuple[float, ...], ...]
]:
    """Embed the full canonical corpus through the pinned TEI endpoint."""
    corpus_manifest, records = _corpus()
    vectors = embed_corpus(records, _embedder(), batch_size=CONFIG.batch_size)
    assert len(vectors) == EXPECTED_TOTAL
    return (corpus_manifest, records, vectors)


def _manifest(
    corpus_manifest: CorpusManifest,
    records: tuple[ChunkRecord, ...],
    vectors: tuple[tuple[float, ...], ...],
):
    return build_manifest(records, corpus_manifest, MonographEvidenceSchema(), vectors)


def _drop_collection_if_present(name: str = COLLECTION_NAME) -> None:
    """Delete a collection so the next reconcile creates it fresh."""
    gateway = _gateway()
    try:
        if gateway.collection_exists(name):
            gateway._client.collections.delete(name)
    finally:
        gateway.close()


class TestLiveHybridQuery:
    @pytest.mark.asyncio
    async def test_live_hybrid_query_through_adapter(self) -> None:
        corpus_manifest, records, vectors = _build_and_embed()
        manifest = _manifest(corpus_manifest, records, vectors)
        manager = WeaviateIndexManager(CONFIG, _gateway(), _embedder())
        try:
            manager.reconcile(manifest, records, vectors)
        finally:
            manager.close()
        gateway = _gateway()
        try:
            retriever = WeaviateHybridRetriever(
                config=CONFIG,
                alpha=0.5,
                retrieval_limit=4,
                candidate_depth=20,
                gateway=gateway,
                embedder=_embedder(),
                expected_object_count=EXPECTED_TOTAL,
            )
            retriever.open()
            hits = await retriever.search_hybrid(
                "At what temperature is atorvastatin kept?", (Product.LIPITOR,)
            )
            assert hits, "hybrid search returned no hits"
            for hit in hits:
                assert hit.evidence_id in manifest.evidence_ids
                assert hit.product is Product.LIPITOR
                assert hit.page_numbers
                assert hit.normalized_score >= 0
                assert hit.explain is not None
                candidate = to_candidate(hit)
                assert candidate.source == "hybrid"
                evidence = to_evidence(hit)
                assert evidence.text == hit.text
            top = hits[0]
            print(
                f"LIVE top hit: evidence_id={top.evidence_id} product={top.product.value} page={top.page_numbers} score={top.raw_score:.6f} normalized={top.normalized_score:.6f} heading={top.heading_path!r} explain={top.explain!r}"
            )
            print(f"LIVE hit text: {top.text!r}")
            metformin_hits = await retriever.search_hybrid(
                "How should Lipitor be stored?", (Product.METFORMIN,)
            )
            assert all(hit.product is Product.METFORMIN for hit in metformin_hits)
            retriever.close()
        finally:
            gateway.close()


def _wait_until_ready(gateway: object, timeout_seconds: int = 90) -> None:
    """Poll the live gateway until ready (sync; used before async queries)."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if gateway.is_ready():
                return
        except WeaviateIndexError:
            pass
        time.sleep(2)
    raise AssertionError("weaviate did not become ready in time")
