"""Hermetic end-to-end tests for the lexical (BM25) index mode.

The reviewer contract: ``healthcare-rag index --mode lexical`` builds and
verifies the sparse-only Weaviate BM25 index with NO embedding service —
no probe, no embedding calls, no vectors, and a manifest that carries no
embedding identity or vector checksum. ``--mode auto`` (the default)
probes the embedding service once with a bounded startup probe and selects
hybrid when it is available, otherwise lexical with the machine-readable
degradation reason. ``--mode hybrid`` is the strict reference path and
fails closed (exit 1) when the embedding service is down or wrong.

All tests are hermetic and offline: the gateway is an in-memory fake, the
embedding service is a monkeypatched ``TEIEmbedder`` or a recording
``urlopen``, and the corpus is the synthetic three-product corpus (6
chunks). No Docker, no SDK, no model downloads.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from healthcare_rag.cli import index_command
from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus
from healthcare_rag.ingestion.weaviate_index import (
    COLLECTION_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    EmbeddingServiceError,
    IndexCancelledError,
    ManifestMismatchError,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexManifest,
    WeaviateUnavailableError,
    build_manifest,
    load_index_manifest,
    write_index_manifest,
)
from healthcare_rag.retrieval.capabilities import REASON_EMBEDDING_UNHEALTHY
from healthcare_rag.retrieval.fingerprints import evidence_uuid
from tests.support.corpus import build_synthetic_corpus

EXPECTED_TOTAL = 6
EXPECTED_PRODUCTS = {"lipitor": 2, "luxturna": 2, "metformin": 2}


def unit_vector(slot: int = 0) -> list[float]:
    """A deterministic unit-norm vector (slot 0 = first basis vector)."""
    return [1.0 if index == slot else 0.0 for index in range(EMBEDDING_DIMENSION)]


def _set_synthetic_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the runtime env at a freshly migrated synthetic corpus."""
    paths = build_synthetic_corpus(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("DOCS_DIR", str(paths.docs_dir))


class FakeGateway:
    """In-memory gateway implementing the ``WeaviateGateway`` protocol.

    ``drop_property`` simulates a server that silently loses a property on
    store, so the lexical property-identity verification can be exercised.
    """

    def __init__(self, *, drop_property: str | None = None) -> None:
        self.objects: dict[UUID, tuple[dict[str, object], tuple[float, ...] | None]] = {}
        self.created_collections: list[str] = []
        self.drop_property = drop_property
        self.closed = False

    def is_ready(self) -> bool:
        return True

    def server_version(self) -> str:
        return "1.39.0"

    def collection_exists(self, name: str) -> bool:
        return name in self.created_collections

    def collection_config(self, name: str) -> dict[str, object]:
        del name
        return MonographEvidenceSchema().canonical_payload()

    def create_collection(self, schema: MonographEvidenceSchema) -> None:
        self.created_collections.append(schema.class_name)

    def upsert_objects(self, objects: Any) -> None:
        for obj in objects:
            properties = dict(obj.properties)
            if self.drop_property is not None:
                properties.pop(self.drop_property, None)
            self.objects[obj.uuid] = (properties, obj.vector)

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[Any, ...]:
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
        for item in ids:
            self.objects.pop(UUID(str(item)), None)

    def count_objects(self) -> int:
        return len(self.objects)

    def hybrid_search(self, **kwargs: object) -> tuple[Any, ...]:
        del kwargs
        return ()

    def close(self) -> None:
        self.closed = True


def _explode_network(*args: object, **kwargs: object) -> object:
    """Any urllib call is a test failure: lexical mode must stay offline."""
    del args, kwargs
    raise AssertionError("lexical index must not contact the network")


def _patch_lexical_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    """Point the CLI at the synthetic corpus with an offline lexical path."""
    _set_synthetic_env(tmp_path, monkeypatch)
    monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)
    monkeypatch.setattr("urllib.request.urlopen", _explode_network)


def _patch_hybrid_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway: FakeGateway,
    *,
    embedder_ready: bool = True,
) -> None:
    """Point the CLI at the synthetic corpus with a ready (or failing) embedder."""
    _set_synthetic_env(tmp_path, monkeypatch)
    monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)

    def _info(self: object) -> dict[str, object]:
        del self
        if not embedder_ready:
            raise WeaviateUnavailableError("embedding service unreachable")
        return {"model_id": EMBEDDING_MODEL_ID}

    monkeypatch.setattr(TEIEmbedder, "info", _info)
    monkeypatch.setattr(
        TEIEmbedder,
        "embed",
        lambda self, texts: tuple(tuple(unit_vector(slot=index)) for index in range(len(texts))),
    )


def _run_index(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    """Run ``index_command.main``; return (exit code, stdout, stderr)."""
    code = index_command.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _manifest_path(tmp_path: Path) -> str:
    return str(tmp_path / "index-manifest.json")


class TestLexicalIndexMode:
    def test_lexical_builds_without_embedding_service_and_no_vectors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Explicit lexical: zero network, zero vectors, strict manifest shape."""
        gateway = FakeGateway()
        _patch_lexical_env(tmp_path, monkeypatch, gateway)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "lexical", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["mode"] == "lexical"
        assert payload["embedding_available"] is False
        assert payload["degradation"] is None
        assert payload["created_collection"] is True
        assert payload["rebuilt_manifest"] is True
        assert payload["upserted"] == EXPECTED_TOTAL
        assert payload["verified_count"] == EXPECTED_TOTAL
        assert payload["checksum_verified"] is None
        assert payload["embedding_model_id"] is None
        assert payload["products"] == EXPECTED_PRODUCTS
        assert gateway.count_objects() == EXPECTED_TOTAL
        # Every stored object carries no vector.
        assert all(vector is None for _props, vector in gateway.objects.values())
        # The written manifest is lexical: no embedding identity, no checksum.
        raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
        assert raw["mode"] == "lexical"
        assert "embedding" not in raw
        assert "vector_checksum" not in raw

    def test_lexical_idempotent_and_prunes_orphans(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A second run is a verified no-op; --reset prunes stale objects."""
        gateway = FakeGateway()
        _patch_lexical_env(tmp_path, monkeypatch, gateway)
        manifest = _manifest_path(tmp_path)
        assert _run_index(["--mode", "lexical", "--manifest", manifest], capsys)[0] == 0
        code, out, err = _run_index(
            ["--mode", "lexical", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["rebuilt_manifest"] is False
        assert payload["created_collection"] is False
        assert payload["pruned"] == 0
        assert payload["verified_count"] == EXPECTED_TOTAL
        assert gateway.count_objects() == EXPECTED_TOTAL

        stale_id = "f" * 24
        gateway.objects[evidence_uuid(stale_id)] = (
            {"evidence_id": stale_id, "product": "lipitor"},
            None,
        )
        code, out, err = _run_index(
            ["--mode", "lexical", "--reset", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["reset"] is True
        assert payload["rebuilt_manifest"] is True
        assert payload["pruned"] == 1
        assert payload["verified_count"] == EXPECTED_TOTAL
        assert gateway.count_objects() == EXPECTED_TOTAL
        assert evidence_uuid(stale_id) not in gateway.objects

    def test_lexical_manifest_strict_shape_and_hybrid_contract(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Lexical manifests carry no embedding contract; hybrid keeps the strict one."""
        del monkeypatch
        paths = build_synthetic_corpus(tmp_path)
        corpus_manifest = load_manifest(paths.manifest_path)
        records = validate_corpus(corpus_manifest, paths.data_dir, paths.docs_dir)
        schema = MonographEvidenceSchema()
        vectors = tuple(tuple(unit_vector(slot=index)) for index in range(len(records)))

        lexical = build_manifest(records, corpus_manifest, schema, (), mode="lexical")
        assert lexical.mode == "lexical"
        assert lexical.embedding is None
        assert lexical.vector_checksum is None
        # Deterministic: the same corpus + mode yields the same fingerprint.
        again = build_manifest(records, corpus_manifest, schema, (), mode="lexical")
        assert again.fingerprint == lexical.fingerprint
        # The serialized form omits the embedding contract entirely.
        dumped = lexical.model_dump(mode="json", exclude_none=True)
        assert "embedding" not in dumped
        assert "vector_checksum" not in dumped

        hybrid = build_manifest(records, corpus_manifest, schema, vectors)
        assert hybrid.mode == "hybrid"
        assert hybrid.embedding is not None
        assert hybrid.vector_checksum is not None

        # Write + load round-trip preserves the mode and the absent contract.
        path = tmp_path / "lexical.json"
        write_index_manifest(path, lexical)
        loaded = load_index_manifest(path)
        assert loaded.mode == "lexical"
        assert loaded.embedding is None
        assert loaded.vector_checksum is None
        assert loaded.fingerprint == lexical.fingerprint

        # A pre-mode hybrid manifest (no "mode" key) loads as hybrid, so
        # existing pinned manifests keep working after this change.
        legacy_payload = hybrid.model_dump(mode="json")
        legacy_payload.pop("mode")
        legacy_path = tmp_path / "legacy-hybrid.json"
        legacy_path.write_text(json.dumps(legacy_payload, indent=2, sort_keys=True) + "\n")
        assert load_index_manifest(legacy_path).mode == "hybrid"

        # Mode-consistency fails closed at construction AND at verify_self:
        # a hybrid manifest missing its embedding contract is rejected, and
        # a hybrid manifest re-labeled lexical fails verify_self.
        missing_checksum = hybrid.model_dump(mode="json")
        missing_checksum.pop("vector_checksum")
        with pytest.raises(ValidationError, match="hybrid index manifests require"):
            WeaviateIndexManifest.model_validate_json(json.dumps(missing_checksum))
        tampered = hybrid.model_copy(update={"mode": "lexical"})
        with pytest.raises(ManifestMismatchError, match="lexical index manifest carries"):
            tampered.verify_self()

    def test_hybrid_strict_unchanged_and_no_silent_mode_switch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Hybrid keeps identity + checksum; a mode-mismatched manifest is rebuilt."""
        gateway = FakeGateway()
        _patch_hybrid_env(tmp_path, monkeypatch, gateway)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "hybrid", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["mode"] == "hybrid"
        assert payload["embedding_available"] is True
        assert payload["degradation"] is None
        assert payload["checksum_verified"] is True
        assert payload["verified_count"] == EXPECTED_TOTAL
        raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
        assert raw["mode"] == "hybrid"
        assert "embedding" in raw and raw["embedding"]["identity"]["model_id"] == EMBEDDING_MODEL_ID
        assert "vector_checksum" in raw

        # Second hybrid run reuses the manifest and stays a verified no-op.
        code, out, err = _run_index(
            ["--mode", "hybrid", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["rebuilt_manifest"] is False
        assert payload["created_collection"] is False
        assert payload["pruned"] == 0

        # A lexical run against the hybrid manifest must NOT reuse it: the
        # mode mismatch forces a rebuild (no silent mid-operation switch).
        code, out, err = _run_index(
            ["--mode", "lexical", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["mode"] == "lexical"
        assert payload["rebuilt_manifest"] is True
        assert payload["checksum_verified"] is None
        assert all(vector is None for _props, vector in gateway.objects.values())

    def test_auto_falls_back_to_lexical_with_bounded_probe_and_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Auto probes once (bounded retries) and degrades to lexical with a reason."""
        gateway = FakeGateway()
        _set_synthetic_env(tmp_path, monkeypatch)
        monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def _failing_urlopen(*args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            raise urllib.error.URLError("embedding service down")

        monkeypatch.setattr("urllib.request.urlopen", _failing_urlopen)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "auto", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["mode"] == "lexical"
        assert payload["embedding_available"] is False
        assert payload["degradation"] == REASON_EMBEDDING_UNHEALTHY
        assert payload["checksum_verified"] is None
        # Bounded: exactly one probe with a single retry — never the full
        # 3-retry index-timeout budget, and no embedding calls after.
        assert len(calls) == 2
        assert all(vector is None for _props, vector in gateway.objects.values())

        # The human render reports the mode and the machine-readable reason.
        code, text, _err = _run_index(["--mode", "auto", "--manifest", manifest], capsys)
        assert code == 0
        assert "mode=lexical" in text
        assert "retrieval: bm25" in text
        assert f"degradation: {REASON_EMBEDDING_UNHEALTHY}" in text

    def test_auto_with_blank_embedding_url_selects_lexical_without_probing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A blank EMBEDDING_BASE_URL selects lexical and never probes the network.

        The compose .env.example ships EMBEDDING_BASE_URL= blank so auto mode
        does not probe services the reviewer did not select.
        """
        gateway = FakeGateway()
        _set_synthetic_env(tmp_path, monkeypatch)
        monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)
        monkeypatch.setenv("EMBEDDING_BASE_URL", "")

        def _must_not_probe(*args: object, **kwargs: object) -> object:
            raise AssertionError("blank embedding endpoint must not be probed")

        monkeypatch.setattr("urllib.request.urlopen", _must_not_probe)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "auto", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["mode"] == "lexical"
        assert payload["embedding_available"] is False
        assert payload["degradation"] == REASON_EMBEDDING_UNHEALTHY
        assert all(vector is None for _props, vector in gateway.objects.values())

    def test_hybrid_down_or_wrong_fails_closed_exit_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Explicit hybrid with a down/wrong embedder exits 1 before any write."""
        gateway = FakeGateway()
        _patch_hybrid_env(tmp_path, monkeypatch, gateway, embedder_ready=False)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "hybrid", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 1
        assert out == ""
        assert "error: embedding service unreachable" in err
        assert "Traceback" not in err
        assert not Path(manifest).exists()
        assert gateway.objects == {}

        # Wrong model identity is equally fatal for explicit hybrid (same
        # corpus/env; only the served model identity changes).
        monkeypatch.setattr(TEIEmbedder, "info", lambda self: {"model_id": "some-other-model"})
        code, _out, err = _run_index(
            ["--mode", "hybrid", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 1
        assert "error: embedding service reports an unexpected model identity" in err
        assert not Path(manifest).exists()
        assert gateway.objects == {}

        # run_index itself refuses the inconsistent capability input before
        # any corpus load, gateway construction, or write.
        calls: list[object] = []

        def _exploding_factory(config: WeaviateIndexConfig) -> WeaviateGateway:
            calls.append(config)
            raise AssertionError("gateway must not be built when hybrid capability is missing")

        with pytest.raises(EmbeddingServiceError, match="--mode lexical"):
            index_command.run_index(
                mode="hybrid",
                embedding_available=False,
                reset=False,
                manifest_path=Path(manifest),
                config=WeaviateIndexConfig(),
                data_dir=Path("/nonexistent"),
                docs_dir=Path("/nonexistent"),
                gateway_factory=_exploding_factory,
            )
        assert calls == []
        assert not Path(manifest).exists()

    def test_lexical_cancellation_propagates_without_partial_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancelled lexical run raises typed cancellation and writes nothing."""
        _set_synthetic_env(tmp_path, monkeypatch)
        gateway = FakeGateway()
        monkeypatch.setattr("urllib.request.urlopen", _explode_network)
        manifest = tmp_path / "lexical.json"
        with pytest.raises(IndexCancelledError, match="cancelled"):
            index_command.run_index(
                mode="lexical",
                embedding_available=False,
                reset=False,
                manifest_path=manifest,
                config=WeaviateIndexConfig(),
                data_dir=Path(tmp_path) / "data",
                docs_dir=Path(tmp_path) / "data" / "monographs",
                gateway_factory=lambda config: gateway,
                should_cancel=lambda: True,
            )
        assert not manifest.exists()
        assert gateway.objects == {}

    def test_lexical_verify_detects_property_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A server that loses a property fails the lexical property identity check."""
        gateway = FakeGateway(drop_property="chunk_text")
        _patch_lexical_env(tmp_path, monkeypatch, gateway)
        manifest = _manifest_path(tmp_path)
        code, out, err = _run_index(
            ["--mode", "lexical", "--format", "json", "--manifest", manifest], capsys
        )
        assert code == 1
        assert out == ""
        assert "properties disagree" in err
        assert "Traceback" not in err
        # The failed verification never publishes a manifest.
        assert not Path(manifest).exists()
        assert COLLECTION_NAME in gateway.created_collections
