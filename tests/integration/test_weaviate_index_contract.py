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
    ManifestMismatchError,
    MonographEvidenceSchema,
    TEIEmbedder,
    VectorChecksumMismatchError,
    WeaviateAuthError,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    build_manifest,
    load_manifest,
)
from healthcare_rag.retrieval.fingerprints import (
    evidence_uuid,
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
    return (manifest, records)


class TestSchema:
    def test_hash_is_pinned(self) -> None:
        assert MonographEvidenceSchema().hash == SCHEMA_HASH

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


class TestManifest:
    def test_build_manifest_deterministic(self, tmp_path: Path) -> None:
        corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
        schema = MonographEvidenceSchema()
        vectors = tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))
        first = build_manifest(records, corpus_manifest, schema, vectors)
        second = build_manifest(records, corpus_manifest, schema, vectors)
        assert first.fingerprint == second.fingerprint
        assert first.model_dump() == second.model_dump()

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

    def test_embed_auth_error_typed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        forbidden = urllib.error.HTTPError("url", 403, "forbidden", {}, None)
        monkeypatch.setattr("urllib.request.urlopen", FakeUrlopen([forbidden]))
        with pytest.raises(WeaviateAuthError):
            TEIEmbedder("http://127.0.0.1:8001").embed(("x",))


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
        return (manifest, records, vectors)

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

    def _build_manifest(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        from healthcare_rag.ingestion import cli as index_cli

        self._env(tmp_path, monkeypatch)
        monkeypatch.setattr(index_cli, "embed_corpus", TestIndexCli._fake_embed)
        output = tmp_path / "manifest.json"
        from healthcare_rag.ingestion.cli import index_main

        assert index_main(["build", "--output", str(output)]) == 0
        return output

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

