from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from healthcare_rag.ingestion import load_manifest, validate_corpus
from healthcare_rag.retrieval.embedding import TEIEmbedder
from healthcare_rag.retrieval.fingerprints import evidence_uuid
from healthcare_rag.retrieval.indexing import (
    GatewayObject,
    ManifestMismatchError,
    MonographEvidenceSchema,
    WeaviateAuthError,
    WeaviateIndexConfig,
    WeaviateIndexManager,
    build_manifest,
    embed_corpus,
)
from tests.fixtures import FakeGateway, build_synthetic_corpus, unit_vector

SCHEMA_HASH = "72c7e9031a3afb81ef737cc98fb916bb1ab0dc7aa495431fa39dc779fd276377"


def _records(corpus_paths: Any) -> tuple[Any, tuple[Any, ...]]:
    manifest = load_manifest(corpus_paths.manifest_path)
    return manifest, validate_corpus(manifest, corpus_paths.data_dir, corpus_paths.docs_dir)


def _vectors(records: Any) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(unit_vector(slot=i)) for i in range(len(records)))


def test_matches_server_detects_extra_property() -> None:
    schema = MonographEvidenceSchema()
    payload = schema.canonical_payload()
    extra = {
        "name": "extra_property",
        "data_type": "text",
        "index_filterable": True,
        "index_searchable": False,
    }
    payload["properties"] = [*payload["properties"], extra]
    assert schema.matches_server(payload) is False


def test_build_manifest_deterministic_and_verify_self(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    vectors = _vectors(records)
    first = build_manifest(records, corpus_manifest, vectors)
    second = build_manifest(records, corpus_manifest, vectors)
    assert first.fingerprint == second.fingerprint
    assert first.model_dump() == second.model_dump()
    # The manifest carries aggregate proof only; the exact canonical ID set is
    # derived from the corpus records at reconcile time, never duplicated.
    assert "evidence_ids" not in first.model_dump()
    for update, match in (
        ({"object_count": 99}, "object_count"),
        ({"products": {"lipitor": 2}}, "per-product"),
        ({"schema_hash": "0" * 64}, "schema hash"),
    ):
        with pytest.raises(ManifestMismatchError, match=match):
            first.model_copy(update=update).verify_self()


def test_manifest_rejects_mode_embedding_mismatch(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    manifest = build_manifest(records, corpus_manifest, _vectors(records))
    with pytest.raises(ManifestMismatchError, match="embedding identity"):
        manifest.model_copy(update={"embedding": None}).verify_self()
    with pytest.raises(ManifestMismatchError, match="embedding identity"):
        manifest.model_copy(update={"mode": "lexical"}).verify_self()


def test_embed_ok_and_auth_error_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps([unit_vector(), unit_vector(slot=1)]).encode("utf-8")
    monkeypatch.setattr("urllib.request.urlopen", mock.mock_open(read_data=payload))
    vectors = TEIEmbedder("http://127.0.0.1:8001").embed(("one", "two"))
    assert len(vectors) == 2
    assert vectors[0] == tuple(unit_vector()) and vectors[1] == tuple(unit_vector(slot=1))
    forbidden = urllib.error.HTTPError("url", 403, "forbidden", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", mock.MagicMock(side_effect=forbidden))
    with pytest.raises(WeaviateAuthError):
        TEIEmbedder("http://127.0.0.1:8001").embed(("x",))


def _manager(gateway: FakeGateway, *, batch_size: int = 8) -> WeaviateIndexManager:
    return WeaviateIndexManager(WeaviateIndexConfig(batch_size=batch_size), gateway)


class _VectorFaultGateway(FakeGateway):
    def __init__(self, fault: str) -> None:
        super().__init__()
        self._fault = fault

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[GatewayObject, ...]:
        fetched = super().fetch_all_objects(include_vectors=include_vectors)
        if not include_vectors:
            return fetched
        vectors = {
            "missing": None,
            "short": (0.5, 0.5, 0.5),
            "nan": tuple([float("nan"), *list(unit_vector())[1:]]),
        }
        return tuple(
            GatewayObject(uuid=obj.uuid, properties=obj.properties, vector=vectors[self._fault])
            for obj in fetched
        )


def test_reconcile_creates_verifies_and_reports_coverage(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    vectors = _vectors(records)
    manifest = build_manifest(records, corpus_manifest, vectors)
    gateway = FakeGateway()
    report = _manager(gateway).reconcile(manifest, records, vectors)
    assert report.created_collection is True and report.upserted == 6 and report.pruned == 0
    assert report.verified_count == 6 and report.vector_coverage_verified is True
    assert report.schema_hash == SCHEMA_HASH
    assert report.products == {"lipitor": 2, "luxturna": 2, "metformin": 2}
    assert gateway.created_collections == ["MonographEvidence"]
    for record in records:
        props, vector = gateway.objects[evidence_uuid(record.chunk_id)]
        assert (props["evidence_id"], props["product"], props["chunk_text"]) == (
            record.chunk_id,
            record.product.value,
            record.text,
        )
        assert vector is not None and len(vector) == len(vectors[0])


def test_reconcile_rejects_invalid_vectors_before_write(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    manifest = build_manifest(records, corpus_manifest, _vectors(records))
    nan_vector = tuple([float("nan"), *list(unit_vector())[1:]])
    with pytest.raises(ManifestMismatchError, match="finite"):
        _manager(FakeGateway()).reconcile(manifest, records, (nan_vector,) * len(records))
    fresh_gateway = FakeGateway()
    with pytest.raises(ManifestMismatchError, match="dimension"):
        _manager(fresh_gateway).reconcile(manifest, records, tuple((0.5,) * 3 for _ in records))
    assert fresh_gateway.created_collections == [] and fresh_gateway.objects == {}


@pytest.mark.parametrize(
    ("fault", "message"),
    (("missing", "carries no vector"), ("short", "dimension"), ("nan", "finite")),
)
def test_reconcile_fails_closed_on_invalid_stored_vectors(
    tmp_path: Path, fault: str, message: str
) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    vectors = _vectors(records)
    manifest = build_manifest(records, corpus_manifest, vectors)
    with pytest.raises(ManifestMismatchError, match=message):
        _manager(_VectorFaultGateway(fault)).reconcile(manifest, records, vectors)


def test_reconcile_verifies_exact_canonical_id_set(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    vectors = _vectors(records)
    manifest = build_manifest(records, corpus_manifest, vectors)

    # Unknown ID: an object whose evidence_id is not in the canonical corpus
    # (prune=False so the tampered object survives to verification).
    gateway = FakeGateway()
    manager = _manager(gateway)
    manager.reconcile(manifest, records, vectors)
    unknown = "unknown-evidence-id"
    gateway.objects[evidence_uuid(unknown)] = (
        {"evidence_id": unknown, "product": "lipitor"},
        None,
    )
    with pytest.raises(ManifestMismatchError, match="outside the canonical corpus"):
        manager.reconcile(manifest, records, vectors, prune=False)

    # Missing ID: the gateway drops one canonical object during the upsert,
    # so the live set is strictly smaller than the canonical set.
    gateway = FakeGateway(drop_upserts=1)
    with pytest.raises(ManifestMismatchError, match="missing canonical evidence ids"):
        _manager(gateway).reconcile(manifest, records, vectors)

    # Duplicate ID: a second live object claims the same canonical evidence_id
    # (prune=False so the duplicate survives to verification).
    gateway = FakeGateway()
    manager = _manager(gateway)
    manager.reconcile(manifest, records, vectors)
    second_id = records[1].chunk_id
    gateway.objects[evidence_uuid("tampered-uuid")] = (
        {"evidence_id": second_id, "product": "lipitor"},
        None,
    )
    with pytest.raises(ManifestMismatchError, match="duplicate evidence ID"):
        manager.reconcile(manifest, records, vectors, prune=False)


def test_reset_recreates_collection_and_corpus_embeds_in_batches(tmp_path: Path) -> None:
    corpus_manifest, records = _records(build_synthetic_corpus(tmp_path))
    vectors = _vectors(records)
    manifest = build_manifest(records, corpus_manifest, vectors)
    gateway = FakeGateway()
    manager = _manager(gateway)
    manager.reconcile(manifest, records, vectors)
    gateway.objects[evidence_uuid("stale-evidence-id")] = ({"evidence_id": "stale"}, vectors[0])
    report = manager.reconcile(manifest, records, vectors, reset_collection=True)
    assert report.created_collection and len(gateway.objects) == len(records)

    stable = unit_vector()
    sizes: list[int] = []

    class RecordingEmbedder:
        def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
            sizes.append(len(texts))
            return tuple(tuple(stable) for _ in texts)

    embedder = RecordingEmbedder()
    embedded = embed_corpus(records[:2], embedder, batch_size=2)
    assert embedded == (tuple(stable), tuple(stable))
    assert sizes == [2]
