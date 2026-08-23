"""Offline contract tests for the Weaviate index tooling (no Docker needed).

Covers the deterministic primitives (UUIDv5 evidence identity, vector
checksum, canonical hashing), the schema identity contract, the index
manifest lifecycle, the TEI embedder failure contracts, idempotent
reconcile (create/upsert/prune/verify), the health snapshot, and the
``index`` CLI subcommands — all against a fake gateway and a monkeypatched
HTTP layer, so the default suite never requires the live stack.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    IndexCancelledError,
    ManifestMismatchError,
    MonographEvidenceSchema,
    SchemaProperty,
    TEIEmbedder,
    VectorChecksumMismatchError,
    WeaviateAuthError,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    WeaviateSchemaError,
    WeaviateUnavailableError,
    build_manifest,
    canonical_record_order,
    embed_corpus,
    load_index_manifest,
    load_manifest,
    object_properties,
    write_index_manifest,
)
from healthcare_rag.retrieval.fingerprints import (
    EVIDENCE_UUID_NAMESPACE,
    EmbeddingVectorError,
    evidence_uuid,
    stable_hash,
    validate_embedding_vector,
    vector_checksum,
)
from tests.support.corpus import build_synthetic_corpus

SCHEMA_HASH = "72c7e9031a3afb81ef737cc98fb916bb1ab0dc7aa495431fa39dc779fd276377"


def unit_vector(dimension: int = EMBEDDING_DIMENSION, slot: int = 0) -> list[float]:
    """A deterministic unit-norm vector (slot 0 = first basis vector)."""
    return [1.0 if index == slot else 0.0 for index in range(dimension)]


def _records(corpus_paths: Any) -> tuple[Any, tuple[Any, ...]]:
    """Load the synthetic corpus manifest and records."""
    manifest = load_manifest(corpus_paths.manifest_path)
    from healthcare_rag.ingestion.manifest import validate_corpus

    records = validate_corpus(manifest, corpus_paths.data_dir, corpus_paths.docs_dir)
    return manifest, records


# ---------------------------------------------------------------------------
# Deterministic primitives
# ---------------------------------------------------------------------------


class TestEvidenceUuid:
    def test_deterministic_and_version5(self) -> None:
        first = evidence_uuid("62d35fb22dbcc12a8fba610b")
        second = evidence_uuid("62d35fb22dbcc12a8fba610b")
        other = evidence_uuid("768033162d2231f6eb408c98")
        assert first == second
        assert first != other
        assert first.version == 5

    def test_pinned_example_values(self) -> None:
        # Pinned so any accidental namespace/algorithm change is visible.
        assert evidence_uuid("62d35fb22dbcc12a8fba610b") == UUID(
            "e8b55925-0616-55c0-904e-2718ea17be9a"
        )
        assert evidence_uuid("768033162d2231f6eb408c98") == UUID(
            "e4dc8aec-0692-5d34-896e-33374a1bc7e5"
        )

    def test_namespace_is_fixed_constant(self) -> None:
        assert str(EVIDENCE_UUID_NAMESPACE) == "e343b17a-4589-579b-a6f9-9fc75ba8a7c3"


class TestVectorChecksum:
    def test_deterministic(self) -> None:
        vectors = (tuple(unit_vector()), tuple(unit_vector(slot=1)))
        assert vector_checksum(vectors) == vector_checksum(vectors)

    def test_order_sensitive(self) -> None:
        a = (tuple(unit_vector()), tuple(unit_vector(slot=1)))
        b = (tuple(unit_vector(slot=1)), tuple(unit_vector()))
        assert vector_checksum(a) != vector_checksum(b)

    def test_value_sensitive(self) -> None:
        a = (tuple(unit_vector()),)
        b = (tuple(unit_vector(slot=1)),)
        assert vector_checksum(a) != vector_checksum(b)

    def test_hex_length(self) -> None:
        assert len(vector_checksum((tuple(unit_vector()),))) == 64


class TestStableHash:
    def test_key_order_independent(self) -> None:
        assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})

    def test_value_sensitive(self) -> None:
        assert stable_hash({"a": 1}) != stable_hash({"a": 2})


class TestValidateEmbeddingVector:
    def test_accepts_unit_vector(self) -> None:
        assert validate_embedding_vector(unit_vector(), dimension=EMBEDDING_DIMENSION) == tuple(
            unit_vector()
        )

    def test_rejects_wrong_dimension(self) -> None:
        with pytest.raises(EmbeddingVectorError, match="dimension"):
            validate_embedding_vector(unit_vector(8), dimension=EMBEDDING_DIMENSION)

    def test_rejects_non_finite(self) -> None:
        bad = unit_vector()
        bad[0] = float("nan")
        with pytest.raises(EmbeddingVectorError, match="non-finite"):
            validate_embedding_vector(bad, dimension=EMBEDDING_DIMENSION)

    def test_rejects_non_normalized_when_required(self) -> None:
        long_vector = [2.0] + [0.0] * (EMBEDDING_DIMENSION - 1)
        with pytest.raises(EmbeddingVectorError, match="normalized"):
            validate_embedding_vector(long_vector, dimension=EMBEDDING_DIMENSION)
        # Explicitly non-normalized identity allows raw vectors.
        assert (
            len(
                validate_embedding_vector(
                    long_vector, dimension=EMBEDDING_DIMENSION, normalize_embeddings=False
                )
            )
            == EMBEDDING_DIMENSION
        )


# ---------------------------------------------------------------------------
# Schema identity
# ---------------------------------------------------------------------------


class TestSchema:
    def test_hash_is_pinned(self) -> None:
        assert MonographEvidenceSchema().hash == SCHEMA_HASH

    def test_no_automatic_vectorizer(self) -> None:
        payload = MonographEvidenceSchema().canonical_payload()
        # Class-level vectorizer is null for named-vector collections; the
        # named vector itself declares vectorizer "none" (caller-supplied).
        assert payload["vectorizer"] is None
        vector_config = payload["vector_config"]["monograph"]
        assert vector_config["vectorizer"] == "none"
        assert vector_config["distance"] == "cosine"

    def test_canonical_properties_present(self) -> None:
        names = [prop.name for prop in MonographEvidenceSchema().properties]
        for expected in (
            "evidence_id",
            "product",
            "source_sha256",
            "source_revision",
            "page",
            "page_numbers",
            "heading_path",
            "section",
            "chunk_text",
            "contextualized",
        ):
            assert expected in names

    def test_matches_server_roundtrip(self) -> None:
        schema = MonographEvidenceSchema()
        assert schema.matches_server(schema.canonical_payload()) is True

    def test_matches_server_detects_extra_property(self) -> None:
        schema = MonographEvidenceSchema()
        payload = schema.canonical_payload()
        payload["properties"] = [
            *payload["properties"],
            {
                "name": "extra_property",
                "data_type": "text",
                "index_filterable": True,
                "index_searchable": False,
            },
        ]
        assert schema.matches_server(payload) is False

    def test_matches_server_detects_distance_change(self) -> None:
        schema = MonographEvidenceSchema()
        payload = schema.canonical_payload()
        payload["vector_config"]["monograph"]["distance"] = "l2"
        assert schema.matches_server(payload) is False

    def test_matches_server_detects_missing_property(self) -> None:
        schema = MonographEvidenceSchema()
        payload = schema.canonical_payload()
        payload["properties"] = payload["properties"][1:]
        assert schema.matches_server(payload) is False

    def test_matches_server_rejects_malformed(self) -> None:
        with pytest.raises(WeaviateSchemaError):
            MonographEvidenceSchema().matches_server({"class": "MonographEvidence"})

    def test_property_definition_strict(self) -> None:
        with pytest.raises(ValueError, match="data_type"):
            SchemaProperty(
                name="bad", data_type="float", index_filterable=True, index_searchable=False
            )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class TestManifest:
    def test_build_manifest_deterministic(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        schema = MonographEvidenceSchema()
        vectors = tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))
        first = build_manifest(records, corpus_manifest, schema, vectors)
        second = build_manifest(records, corpus_manifest, schema, vectors)
        assert first.fingerprint == second.fingerprint
        assert first.model_dump() == second.model_dump()

    def test_build_manifest_identity_fields(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        schema = MonographEvidenceSchema()
        vectors = tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))
        manifest = build_manifest(records, corpus_manifest, schema, vectors)
        assert manifest.object_count == len(records) == 6
        assert manifest.products == {"lipitor": 2, "luxturna": 2, "metformin": 2}
        ordered = canonical_record_order(records)
        assert manifest.evidence_ids == tuple(record.chunk_id for record in ordered)
        assert manifest.corpus_fingerprint == corpus_manifest.corpus_fingerprint
        assert manifest.index_fingerprint == corpus_manifest.index_fingerprint.digest
        assert manifest.schema_hash == SCHEMA_HASH
        assert manifest.vector_checksum == vector_checksum(vectors)
        assert manifest.embedding.identity.model_id == "Qwen/Qwen3-Embedding-0.6B"
        assert manifest.embedding.identity.dimension == EMBEDDING_DIMENSION
        assert manifest.embedding.identity.normalize_embeddings is True
        assert manifest.embedding.pooling == "last_token"
        assert manifest.embedding.instruction is None

    def test_build_manifest_vector_count_mismatch(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        with pytest.raises(ManifestMismatchError, match="vector count"):
            build_manifest(
                records,
                corpus_manifest,
                MonographEvidenceSchema(),
                (tuple(unit_vector()),),
            )

    def test_manifest_verify_self_rejects_tampering(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        manifest = build_manifest(
            records,
            corpus_manifest,
            MonographEvidenceSchema(),
            tuple(tuple(unit_vector(slot=i)) for i in range(len(records))),
        )
        tampered = manifest.model_copy(update={"object_count": 99})
        with pytest.raises(ManifestMismatchError, match="object_count"):
            tampered.verify_self()
        tampered = manifest.model_copy(update={"products": {"lipitor": 2}})
        with pytest.raises(ManifestMismatchError, match="per-product"):
            tampered.verify_self()
        tampered = manifest.model_copy(update={"schema_hash": "0" * 64})
        with pytest.raises(ManifestMismatchError, match="schema hash"):
            tampered.verify_self()

    def test_manifest_io_roundtrip(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        manifest = build_manifest(
            records,
            corpus_manifest,
            MonographEvidenceSchema(),
            tuple(tuple(unit_vector(slot=i)) for i in range(len(records))),
        )
        path = tmp_path / "manifest.json"
        write_index_manifest(path, manifest)
        loaded = load_index_manifest(path)
        assert loaded == manifest
        assert loaded.fingerprint == manifest.fingerprint

    def test_load_manifest_rejects_tampered_file(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        manifest = build_manifest(
            records,
            corpus_manifest,
            MonographEvidenceSchema(),
            tuple(tuple(unit_vector(slot=i)) for i in range(len(records))),
        )
        path = tmp_path / "manifest.json"
        write_index_manifest(path, manifest)
        payload = json.loads(path.read_text())
        payload["object_count"] = 3
        path.write_text(json.dumps(payload))
        with pytest.raises(ManifestMismatchError):
            load_index_manifest(path)


class TestObjectProperties:
    def test_maps_record_to_canonical_properties(self, tmp_path: Path) -> None:
        _, records = _records(build_synthetic_corpus(tmp_path))
        props = object_properties(records[0])
        assert props["evidence_id"] == records[0].chunk_id
        assert props["product"] == records[0].product.value
        assert props["source_sha256"] == records[0].source_sha256
        assert props["source_revision"] == records[0].source_revision
        assert props["page"] == records[0].page_numbers[0]
        assert props["page_numbers"] == [str(page) for page in records[0].page_numbers]
        assert props["chunk_text"] == records[0].text
        assert props["contextualized"] == records[0].contextualized


# ---------------------------------------------------------------------------
# TEI embedder (monkeypatched HTTP)
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        self._payload = payload
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class FakeUrlopen:
    """Scripted urlopen replacement: (status, payload) per call, then raise."""

    def __init__(self, calls: list[tuple[int, object] | Exception]) -> None:
        self._calls = calls

    def __call__(self, _request: object, timeout: float | None = None) -> FakeResponse:
        if not self._calls:
            raise AssertionError("urlopen called more times than scripted")
        scripted = self._calls.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        status, payload = scripted
        if status >= 400:
            raise urllib.error.HTTPError("url", status, f"status {status}", {}, None)
        return FakeResponse(payload)


def _embed_payload(*vectors: list[float]) -> list[list[float]]:
    return [list(vector) for vector in vectors]


class TestTEIEmbedder:
    def test_embed_ok(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "urllib.request.urlopen",
            FakeUrlopen([(200, _embed_payload(unit_vector(), unit_vector(slot=1)))]),
        )
        embedder = TEIEmbedder("http://127.0.0.1:8001")
        vectors = embedder.embed(("one", "two"))
        assert len(vectors) == 2
        assert vectors[0] == tuple(unit_vector())
        assert vectors[1] == tuple(unit_vector(slot=1))

    def test_embed_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        embedder = TEIEmbedder("http://127.0.0.1:8001")
        assert embedder.embed(()) == ()

    def test_embed_dimension_mismatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from healthcare_rag.ingestion.weaviate_index import EmbeddingDimensionError

        monkeypatch.setattr(
            "urllib.request.urlopen", FakeUrlopen([(200, _embed_payload(unit_vector(8)))])
        )
        with pytest.raises(EmbeddingDimensionError, match="dimension"):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))

    def test_embed_non_finite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bad = unit_vector()
        bad[0] = float("inf")
        monkeypatch.setattr("urllib.request.urlopen", FakeUrlopen([(200, _embed_payload(bad))]))
        with pytest.raises(WeaviateIndexError, match="invalid vector"):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))

    def test_embed_not_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        long_vector = [2.0] + [0.0] * (EMBEDDING_DIMENSION - 1)
        monkeypatch.setattr(
            "urllib.request.urlopen", FakeUrlopen([(200, _embed_payload(long_vector))])
        )
        with pytest.raises(WeaviateIndexError, match="invalid vector"):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))

    def test_embed_retries_transient_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        transient = urllib.error.HTTPError("url", 503, "unavailable", {}, None)
        monkeypatch.setattr(
            "urllib.request.urlopen",
            FakeUrlopen([transient, transient, (200, _embed_payload(unit_vector()))]),
        )
        vectors = TEIEmbedder("http://127.0.0.1:8001", max_retries=3).embed(("x",))
        assert len(vectors) == 1

    def test_embed_retries_exhausted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        transient = urllib.error.HTTPError("url", 503, "unavailable", {}, None)
        monkeypatch.setattr(
            "urllib.request.urlopen", FakeUrlopen([transient, transient, transient, transient])
        )
        with pytest.raises(WeaviateIndexError, match="status 503"):
            TEIEmbedder("http://127.0.0.1:8001", max_retries=3).embed(("x",))

    def test_embed_client_error_fails_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bad_request = urllib.error.HTTPError("url", 422, "unprocessable", {}, None)
        monkeypatch.setattr("urllib.request.urlopen", FakeUrlopen([bad_request]))
        with pytest.raises(WeaviateIndexError, match="status 422"):
            TEIEmbedder("http://127.0.0.1:8001", max_retries=3).embed(("x",))

    def test_embed_auth_error_typed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        forbidden = urllib.error.HTTPError("url", 403, "forbidden", {}, None)
        monkeypatch.setattr("urllib.request.urlopen", FakeUrlopen([forbidden]))
        with pytest.raises(WeaviateAuthError):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))

    def test_embed_connection_error_after_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "urllib.request.urlopen",
            FakeUrlopen([urllib.error.URLError("down")] * 4),
        )
        with pytest.raises(WeaviateIndexError, match="unreachable"):
            TEIEmbedder("http://127.0.0.1:8001", max_retries=3).embed(("x",))

    def test_embed_wrong_shape(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("urllib.request.urlopen", FakeUrlopen([(200, {"embeddings": []})]))
        with pytest.raises(WeaviateIndexError, match="response shape"):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))

    def test_embed_wrong_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "urllib.request.urlopen", FakeUrlopen([(200, _embed_payload(unit_vector()))])
        )
        with pytest.raises(WeaviateIndexError, match="response shape"):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x", "y"))

    def test_info_and_health(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "urllib.request.urlopen",
            FakeUrlopen(
                [
                    (200, {"model_id": "/models/qwen3-embedding"}),
                    (200, {"status": "healthy"}),
                ]
            ),
        )
        embedder = TEIEmbedder("http://127.0.0.1:8001")
        assert embedder.info()["model_id"] == "/models/qwen3-embedding"
        assert embedder.health()["status"] == "healthy"


# ---------------------------------------------------------------------------
# Fake gateway + manager reconcile/health contracts
# ---------------------------------------------------------------------------


class FakeGateway:
    """In-memory gateway implementing the ``WeaviateGateway`` protocol."""

    def __init__(
        self,
        *,
        ready: bool = True,
        fail_ready: WeaviateIndexError | None = None,
        drop_upserts: int = 0,
        server_config: dict[str, object] | None = None,
    ) -> None:
        self.objects: dict[UUID, tuple[dict[str, object], tuple[float, ...] | None]] = {}
        self.created_collections: list[str] = []
        self.ready = ready
        self.fail_ready = fail_ready
        self.drop_upserts = drop_upserts
        self.server_config = server_config
        self.closed = False
        self.search_results: tuple[Any, ...] | list[Any] = ()

    def _fail(self) -> None:
        """Raise the scripted typed failure from every gateway method."""
        if self.fail_ready is not None:
            raise self.fail_ready

    def is_ready(self) -> bool:
        self._fail()
        return self.ready

    def server_version(self) -> str:
        self._fail()
        return "1.39.0"

    def collection_exists(self, name: str) -> bool:
        self._fail()
        return name in self.created_collections

    def collection_config(self, name: str) -> dict[str, object]:
        self._fail()
        if self.server_config is not None:
            return self.server_config
        return MonographEvidenceSchema().canonical_payload()

    def create_collection(self, schema: MonographEvidenceSchema) -> None:
        self._fail()
        self.created_collections.append(schema.class_name)

    def upsert_objects(self, objects: Any) -> None:
        self._fail()
        kept = list(objects)
        if self.drop_upserts:
            kept = kept[: -self.drop_upserts]
        for obj in kept:
            self.objects[obj.uuid] = (dict(obj.properties), obj.vector)

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[Any, ...]:
        self._fail()
        fetched = []
        for obj_uuid, (properties, vector) in self.objects.items():
            fetched.append(
                type(
                    "FakeGatewayObject",
                    (),
                    {
                        "uuid": obj_uuid,
                        "properties": properties,
                        "vector": vector if include_vectors else None,
                    },
                )()
            )
        return tuple(fetched)

    def delete_objects_by_id(self, ids: Any) -> None:
        self._fail()
        for item in ids:
            self.objects.pop(UUID(str(item)), None)

    def count_objects(self) -> int:
        self._fail()
        return len(self.objects)

    def hybrid_search(self, **kwargs: object) -> tuple[Any, ...]:
        self._fail()
        return tuple(self.search_results)

    def close(self) -> None:
        self.closed = True


class TestReconcile:
    def _manifest_and_records(self, tmp_path: Path) -> tuple[Any, Any, tuple[Any, ...]]:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        vectors = tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))
        manifest = build_manifest(records, corpus_manifest, MonographEvidenceSchema(), vectors)
        return manifest, records, vectors

    def _manager(self, gateway: FakeGateway, *, batch_size: int = 8) -> WeaviateIndexManager:
        config = WeaviateIndexConfig(batch_size=batch_size)
        return WeaviateIndexManager(config, gateway, TEIEmbedder("http://127.0.0.1:8001"))

    def test_reconcile_creates_and_verifies(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        report = self._manager(gateway).reconcile(manifest, records, vectors)
        assert report.created_collection is True
        assert report.upserted == 6
        assert report.pruned == 0
        assert report.verified_count == 6
        assert report.checksum_verified is True
        assert report.schema_hash == SCHEMA_HASH
        assert report.products == {"lipitor": 2, "luxturna": 2, "metformin": 2}
        assert gateway.created_collections == ["MonographEvidence"]
        for record in records:
            obj_uuid = evidence_uuid(record.chunk_id)
            assert obj_uuid in gateway.objects
            props = gateway.objects[obj_uuid][0]
            assert props["evidence_id"] == record.chunk_id
            assert props["product"] == record.product.value
            assert props["chunk_text"] == record.text

    def test_reconcile_idempotent_second_run(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = self._manager(gateway)
        first = manager.reconcile(manifest, records, vectors)
        second = manager.reconcile(manifest, records, vectors)
        assert first.created_collection is True
        assert second.created_collection is False
        assert second.pruned == 0
        assert second.verified_count == 6
        assert gateway.count_objects() == 6

    def test_reconcile_prunes_orphans_and_duplicates(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = self._manager(gateway)
        manager.reconcile(manifest, records, vectors)
        # A stale evidence ID (valid shape, not in the manifest) and an object
        # whose UUID does not match its evidence ID (duplicate/foreign).
        stale_id = "f" * 24
        gateway.objects[evidence_uuid(stale_id)] = (
            {"evidence_id": stale_id, "product": "lipitor"},
            tuple(unit_vector()),
        )
        foreign_uuid = UUID("00000000-0000-4000-8000-000000000001")
        gateway.objects[foreign_uuid] = (
            {"evidence_id": records[0].chunk_id, "product": "lipitor"},
            tuple(unit_vector()),
        )
        report = manager.reconcile(manifest, records, vectors)
        assert report.pruned == 2
        assert gateway.count_objects() == 6
        assert evidence_uuid(stale_id) not in gateway.objects
        assert foreign_uuid not in gateway.objects

    def test_reconcile_no_prune_keeps_orphans_and_fails_verification(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = self._manager(gateway)
        manager.reconcile(manifest, records, vectors)
        stale_id = "f" * 24
        gateway.objects[evidence_uuid(stale_id)] = (
            {"evidence_id": stale_id, "product": "lipitor"},
            tuple(unit_vector()),
        )
        with pytest.raises(ManifestMismatchError, match="object count"):
            manager.reconcile(manifest, records, vectors, prune=False)

    def test_reconcile_checksum_mismatch_before_write(self, tmp_path: Path) -> None:
        manifest, records, _ = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = self._manager(gateway)
        tampered = list(records)
        bad_vectors = tuple(tuple(unit_vector(slot=2)) for _ in records)
        with pytest.raises(VectorChecksumMismatchError, match="checksum"):
            manager.reconcile(manifest, tampered, bad_vectors)
        assert gateway.created_collections == []
        assert gateway.objects == {}

    def test_reconcile_detects_lost_upsert(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway(drop_upserts=1)
        with pytest.raises(ManifestMismatchError, match="object count"):
            self._manager(gateway).reconcile(manifest, records, vectors)

    def test_reconcile_schema_mismatch_raises(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        payload = MonographEvidenceSchema().canonical_payload()
        payload["vector_config"]["monograph"]["distance"] = "l2"
        gateway = FakeGateway(server_config=payload)
        gateway.created_collections.append("MonographEvidence")
        with pytest.raises(WeaviateSchemaError, match="does not match"):
            self._manager(gateway).reconcile(manifest, records, vectors)

    def test_ensure_schema_refuses_missing_without_create(self) -> None:
        gateway = FakeGateway()
        with pytest.raises(WeaviateSchemaError, match="does not exist"):
            self._manager(gateway).ensure_schema(create_if_missing=False)

    def test_reconcile_cancellation_between_batches(self, tmp_path: Path) -> None:
        manifest, records, vectors = self._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        calls = {"count": 0}

        def should_cancel() -> bool:
            calls["count"] += 1
            return calls["count"] >= 2

        with pytest.raises(IndexCancelledError, match="cancelled"):
            self._manager(gateway, batch_size=2).reconcile(
                manifest, records, vectors, should_cancel=should_cancel
            )

    def test_embed_corpus_cancellation(self, tmp_path: Path) -> None:
        _, records = _records(build_synthetic_corpus(tmp_path))
        with pytest.raises(IndexCancelledError, match="cancelled"):
            embed_corpus(
                records,
                TEIEmbedder("http://127.0.0.1:8001"),
                batch_size=2,
                should_cancel=lambda: True,
            )


class TestHealth:
    def test_health_ready(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        manifest, records, vectors = TestReconcile()._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = WeaviateIndexManager(
            WeaviateIndexConfig(), gateway, TEIEmbedder("http://127.0.0.1:8001")
        )
        manager.reconcile(manifest, records, vectors)
        monkeypatch.setattr(
            TEIEmbedder, "info", lambda self: {"model_id": "/models/qwen3-embedding"}
        )
        monkeypatch.setattr(
            TEIEmbedder, "embed", lambda self, texts: tuple(tuple(unit_vector()) for _ in texts)
        )
        health = manager.health(manifest)
        assert health.ready is True
        assert health.server_version == "1.39.0"
        assert health.collection_exists is True
        assert health.schema_matches is True
        assert health.object_count == 6
        assert health.expected_count == 6
        assert health.counts_match is True
        assert health.embedding_service is True
        assert health.embedding_dimension == EMBEDDING_DIMENSION
        assert health.embedding_normalized is True
        assert health.issues == ()

    def test_health_not_ready_when_gateway_down(self) -> None:
        gateway = FakeGateway(ready=False)
        health = WeaviateIndexManager(
            WeaviateIndexConfig(), gateway, TEIEmbedder("http://127.0.0.1:8001")
        ).health(None, probe_embedding=False)
        assert health.ready is False
        assert "weaviate is not ready" in health.issues

    def test_health_reports_count_mismatch(self, tmp_path: Path) -> None:
        manifest, records, vectors = TestReconcile()._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = WeaviateIndexManager(
            WeaviateIndexConfig(), gateway, TEIEmbedder("http://127.0.0.1:8001")
        )
        manager.reconcile(manifest, records, vectors)
        gateway.objects.pop(next(iter(gateway.objects)))
        health = manager.health(manifest, probe_embedding=False)
        assert health.counts_match is False
        assert health.ready is False
        assert any("object count" in issue for issue in health.issues)

    def test_health_reports_schema_mismatch(self, tmp_path: Path) -> None:
        manifest, _records, _vectors = TestReconcile()._manifest_and_records(tmp_path)
        payload = MonographEvidenceSchema().canonical_payload()
        payload["properties"] = payload["properties"][:-1]
        gateway = FakeGateway(server_config=payload)
        gateway.created_collections.append("MonographEvidence")
        health = WeaviateIndexManager(
            WeaviateIndexConfig(), gateway, TEIEmbedder("http://127.0.0.1:8001")
        ).health(manifest, probe_embedding=False)
        assert health.schema_matches is False
        assert health.ready is False

    def test_health_embedding_probe_failure_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion.weaviate_index import EmbeddingServiceError

        manifest, records, vectors = TestReconcile()._manifest_and_records(tmp_path)
        gateway = FakeGateway()
        manager = WeaviateIndexManager(
            WeaviateIndexConfig(), gateway, TEIEmbedder("http://127.0.0.1:8001")
        )
        manager.reconcile(manifest, records, vectors)
        monkeypatch.setattr(
            TEIEmbedder, "info", lambda self: {"model_id": "/models/qwen3-embedding"}
        )

        def fail_embed(self: object, texts: Any) -> Any:
            raise EmbeddingServiceError("down")

        monkeypatch.setattr(TEIEmbedder, "embed", fail_embed)
        health = manager.health(manifest)
        assert health.embedding_service is True
        assert health.embedding_dimension is None
        assert health.ready is False
        assert any("embedding probe failed" in issue for issue in health.issues)


# ---------------------------------------------------------------------------
# Index CLI subcommands (fake gateway, no network)
# ---------------------------------------------------------------------------


class TestIndexCli:
    def _env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        paths = build_synthetic_corpus(tmp_path)
        monkeypatch.setenv("DATA_DIR", str(paths.data_dir))
        monkeypatch.setenv("DOCS_DIR", str(paths.docs_dir))

    @staticmethod
    def _fake_embed(
        records: Any, embedder: object, batch_size: int, should_cancel: Any = None
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))

    def _build_manifest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Path:
        from healthcare_rag.ingestion import cli as index_cli

        self._env(tmp_path, monkeypatch)
        monkeypatch.setattr(index_cli, "embed_corpus", TestIndexCli._fake_embed)
        output = tmp_path / "manifest.json"
        from healthcare_rag.ingestion.cli import index_main

        assert index_main(["build", "--output", str(output)]) == 0
        return output

    def test_cli_manifest_view(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._env(tmp_path, monkeypatch)
        from healthcare_rag.ingestion.cli import index_main

        assert index_main(["manifest"]) == 0

    def test_cli_build_writes_deterministic_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = self._build_manifest(tmp_path, monkeypatch)
        manifest = load_index_manifest(output)
        assert manifest.object_count == 6
        assert manifest.products == {"lipitor": 2, "luxturna": 2, "metformin": 2}

    def test_cli_reconcile_idempotent_with_prune(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion import cli as index_cli
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        gateway = FakeGateway()
        monkeypatch.setattr(index_cli, "embed_corpus", TestIndexCli._fake_embed)

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        first = index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory)
        assert first == 0
        assert gateway.count_objects() == 6
        stale_id = "f" * 24
        gateway.objects[evidence_uuid(stale_id)] = (
            {"evidence_id": stale_id, "product": "lipitor"},
            tuple(unit_vector()),
        )
        second = index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory)
        assert second == 0
        assert gateway.count_objects() == 6
        third = index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory)
        assert third == 0
        assert gateway.created_collections == ["MonographEvidence"]

    def test_cli_reconcile_checksum_mismatch_exits_nonzero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        payload = json.loads(output.read_text())
        payload["vector_checksum"] = "0" * 64
        output.write_text(json.dumps(payload))
        gateway = FakeGateway()

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        assert index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory) == 1
        assert gateway.objects == {}

    def test_cli_reconcile_corpus_drift_exits_nonzero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        gateway = FakeGateway()

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        # Change the corpus content so the recomputed corpus fingerprint drifts.
        paths = build_synthetic_corpus(tmp_path / "other", source_bytes=b"drifted-source-bytes")
        monkeypatch.setenv("DATA_DIR", str(paths.data_dir))
        monkeypatch.setenv("DOCS_DIR", str(paths.docs_dir))
        assert index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory) == 1

    def test_cli_health_ready_and_not(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        monkeypatch.setattr(
            TEIEmbedder, "info", lambda self: {"model_id": "/models/qwen3-embedding"}
        )
        monkeypatch.setattr(
            TEIEmbedder, "embed", lambda self, texts: tuple(tuple(unit_vector()) for _ in texts)
        )
        gateway = FakeGateway()

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        assert index_main(["health", "--manifest", str(output)], gateway_factory=factory) == 0
        gateway.ready = False
        assert index_main(["health", "--manifest", str(output)], gateway_factory=factory) == 1

    def test_cli_unknown_command_exits_2(self) -> None:
        from healthcare_rag.ingestion.cli import index_main

        with pytest.raises(SystemExit) as info:
            index_main(["frobnicate"])
        assert info.value.code == 2

    def test_cli_cancellation_exits_nonzero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        gateway = FakeGateway()

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        exit_code = index_main(
            ["reconcile", "--manifest", str(output)],
            gateway_factory=factory,
            should_cancel=lambda: True,
        )
        assert exit_code == 1

    def test_cli_typed_error_message_is_content_free(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from healthcare_rag.ingestion import cli as index_cli
        from healthcare_rag.ingestion.cli import index_main

        output = self._build_manifest(tmp_path, monkeypatch)
        monkeypatch.setattr(index_cli, "embed_corpus", TestIndexCli._fake_embed)
        gateway = FakeGateway(fail_ready=WeaviateUnavailableError("weaviate unreachable"))

        def factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            return gateway

        assert index_main(["reconcile", "--manifest", str(output)], gateway_factory=factory) == 1
        captured = capsys.readouterr()
        # Process boundary contract: a typed one-line message, never a
        # traceback or raw payload dump.
        assert "error:" in captured.err
        assert "Traceback" not in captured.err
