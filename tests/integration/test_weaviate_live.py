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
import subprocess
import time
from contextlib import suppress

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
    EMBEDDING_DIMENSION,
    GatewayObject,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    WeaviateSchemaError,
    build_manifest,
    embed_corpus,
    evidence_uuid,
    load_corpus,
)
from healthcare_rag.retrieval.fingerprints import vector_checksum
from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVIATE_LIVE_TESTS") != "1",
    reason="requires the live Weaviate stack (set WEAVIATE_LIVE_TESTS=1)",
)

CONFIG = WeaviateIndexConfig()
DATA_DIR = REPO_ROOT / "corpus"
DOCS_DIR = DATA_DIR / "sources"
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
            if gateway.collection_exists(name):  # type: ignore[attr-defined]
                return
        except WeaviateIndexError:
            pass
        time.sleep(2)
    raise AssertionError(f"collection {name} did not become visible in time")


def _embedder() -> TEIEmbedder:
    return TEIEmbedder(
        CONFIG.embedding_base_url,
        max_retries=CONFIG.max_retries,
        timeout=CONFIG.timeout_seconds,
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
    return corpus_manifest, records, vectors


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


class TestLiveReconcile:
    def test_live_reconcile_twice_idempotent_with_prune_and_parity(self) -> None:
        _drop_collection_if_present()
        corpus_manifest, records, vectors = _build_and_embed()
        manifest = _manifest(corpus_manifest, records, vectors)
        manager = WeaviateIndexManager(CONFIG, _gateway(), _embedder())
        try:
            # --- first reconcile: creates the collection ----------------------
            first = manager.reconcile(manifest, records, vectors)
            assert first.created_collection is True
            assert first.pruned == 0
            assert first.verified_count == EXPECTED_TOTAL
            assert first.products == EXPECTED_COUNTS

            # --- second reconcile: idempotent (no prune, same verification) ---
            second = manager.reconcile(manifest, records, vectors)
            assert second.created_collection is False
            assert second.pruned == 0
            assert second.verified_count == EXPECTED_TOTAL

            # --- explicit prune of an orphan object ---------------------------
            orphan_id = "f" * 24
            manager.gateway.upsert_objects(
                (
                    GatewayObject(
                        uuid=evidence_uuid(orphan_id),
                        properties={
                            "evidence_id": orphan_id,
                            "product": "lipitor",
                            "source_sha256": "0" * 64,
                            "source_revision": "0" * 16,
                            "page": 1,
                            "page_numbers": ["1"],
                            "heading_path": "",
                            "section": "",
                            "chunk_text": "orphan object",
                            "contextualized": "orphan object",
                        },
                        vector=vectors[0],
                    ),
                )
            )
            assert manager.gateway.count_objects() == EXPECTED_TOTAL + 1
            third = manager.reconcile(manifest, records, vectors)
            assert third.pruned == 1
            assert manager.gateway.count_objects() == EXPECTED_TOTAL

            # --- corpus parity: exact mapping, no orphans/duplicates ----------
            fetched = manager.gateway.fetch_all_objects(include_vectors=True)
            assert len(fetched) == EXPECTED_TOTAL
            by_id = {str(obj.properties["evidence_id"]): obj for obj in fetched}
            assert set(by_id) == set(manifest.evidence_ids)
            counts: dict[str, int] = {}
            for obj in fetched:
                assert obj.uuid == evidence_uuid(str(obj.properties["evidence_id"]))
                product = str(obj.properties["product"])
                counts[product] = counts.get(product, 0) + 1
            assert counts == EXPECTED_COUNTS
            ordered = tuple(
                by_id[evidence_id].vector
                for evidence_id in manifest.evidence_ids
                if by_id[evidence_id].vector is not None
            )
            assert len(ordered) == EXPECTED_TOTAL
            assert vector_checksum(ordered) == manifest.vector_checksum
        finally:
            manager.close()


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
                gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
                embedder=_embedder(),  # type: ignore[arg-type] - protocol duck-typing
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
                f"LIVE top hit: evidence_id={top.evidence_id} "
                f"product={top.product.value} page={top.page_numbers} "
                f"score={top.raw_score:.6f} normalized={top.normalized_score:.6f} "
                f"heading={top.heading_path!r} explain={top.explain!r}"
            )
            print(f"LIVE hit text: {top.text!r}")
            # Product filter is deterministic: metformin queries never see lipitor.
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
            if gateway.is_ready():  # type: ignore[attr-defined] - protocol duck-typing
                return
        except WeaviateIndexError:
            pass
        time.sleep(2)
    raise AssertionError("weaviate did not become ready in time")


class TestLiveRestart:
    @pytest.mark.asyncio
    async def test_live_restart_container_then_query_again(self) -> None:
        corpus_manifest, records, vectors = _build_and_embed()
        manifest = _manifest(corpus_manifest, records, vectors)
        manager = WeaviateIndexManager(CONFIG, _gateway(), _embedder())
        try:
            manager.reconcile(manifest, records, vectors)
        finally:
            manager.close()

        # --- restart the Weaviate container (real restart, no reset) ----------
        result = subprocess.run(
            ["docker", "compose", "restart", "weaviate"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stderr

        gateway = _connect()
        try:
            retriever = WeaviateHybridRetriever(
                config=CONFIG,
                alpha=0.5,
                retrieval_limit=4,
                gateway=gateway,  # type: ignore[arg-type] - protocol duck-typing
                embedder=_embedder(),  # type: ignore[arg-type] - protocol duck-typing
                expected_object_count=EXPECTED_TOTAL,
            )
            retriever.open()
            evidence = await retriever.retrieve(
                "What adverse reactions are listed for atorvastatin?", (Product.LIPITOR,)
            )
            assert evidence, "post-restart query returned no evidence"
            assert all(item.evidence_id in manifest.evidence_ids for item in evidence)
            print(
                f"LIVE post-restart top evidence: {evidence[0].evidence_id} "
                f"score={evidence[0].score:.6f}"
            )
            retriever.close()
        finally:
            gateway.close()


class TestLiveStaleSchema:
    def test_live_stale_schema_fails_closed(self) -> None:
        from weaviate.collections.classes.config import DataType, Property

        scratch = "ScratchStaleEvidence"
        _drop_collection_if_present(scratch)
        gateway = _connect()
        try:
            # A live collection whose schema does not match the canonical one.
            gateway.client.collections.create(
                name=scratch,
                properties=[Property(name="evidence_id", data_type=DataType.TEXT)],
            )
            config = WeaviateIndexConfig(collection=scratch)
            manager = WeaviateIndexManager(config, gateway, _embedder())
            with pytest.raises(WeaviateSchemaError, match="does not match"):
                manager.ensure_schema(create_if_missing=False)
            # A missing collection is also fail-closed.
            missing = WeaviateIndexConfig(collection="MissingEvidence")
            missing_manager = WeaviateIndexManager(missing, gateway, _embedder())
            with pytest.raises(WeaviateSchemaError, match="does not exist"):
                missing_manager.ensure_schema(create_if_missing=False)
        finally:
            with suppress(Exception):
                gateway.client.collections.delete(scratch)
            gateway.close()

    def test_live_health_snapshot(self) -> None:
        gateway = _connect()
        _wait_for_collection(gateway, COLLECTION_NAME)
        manager = WeaviateIndexManager(CONFIG, gateway, _embedder())
        try:
            health = manager.health(None)
            assert health.ready is True, health.issues
            assert health.server_version == "1.39.0"
            assert health.collection_exists is True
            assert health.schema_matches is True
            assert health.embedding_service is True
            assert health.embedding_dimension == EMBEDDING_DIMENSION
            assert health.embedding_normalized is True
            print(
                f"LIVE health: version={health.server_version} "
                f"collection={health.collection_exists} schema={health.schema_matches} "
                f"objects={health.object_count} embedding_dim={health.embedding_dimension}"
            )
        finally:
            manager.close()
