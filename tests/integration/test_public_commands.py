"""Hermetic end-to-end tests for the public CLI surface (ask/doctor/index/serve).

Runs the real public entry (:func:`healthcare_rag.cli.interactive.main`) and
the one-command index orchestrator (:mod:`healthcare_rag.cli.index_command`)
with fakes — no Docker, no network, no model weights. The synthetic corpus
comes from :func:`tests.support.corpus.build_synthetic_corpus`, so every
command runs against canonical envelopes. Eight end-to-end tests cover the
command roster, doctor privacy, ask outcomes, serve delegation, and the
index contract (create/idempotent/reset/fail-closed) — no status/field
permutations.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from healthcare_rag.cli import index_command, interactive
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateUnavailableError,
)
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


def _run_cli(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    """Run the public CLI entry; return (exit code, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", *argv])
    try:
        interactive.main()
    except SystemExit as error:
        captured = capsys.readouterr()
        code = error.code if isinstance(error.code, int) else 2
        return code, captured.out, captured.err
    captured = capsys.readouterr()
    return 0, captured.out, captured.err


class FakeGateway:
    """In-memory gateway implementing the ``WeaviateGateway`` protocol."""

    def __init__(self, *, drop_upserts: int = 0) -> None:
        self.objects: dict[UUID, tuple[dict[str, object], tuple[float, ...] | None]] = {}
        self.created_collections: list[str] = []
        self.drop_upserts = drop_upserts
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
        kept = list(objects)
        if self.drop_upserts:
            kept = kept[: -self.drop_upserts]
        for obj in kept:
            self.objects[obj.uuid] = (dict(obj.properties), obj.vector)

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


def _fake_embed(
    records: Any,
    embedder: object,
    *,
    batch_size: int,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Deterministic fake embedding: one basis vector per record index."""
    del embedder, batch_size, should_cancel
    return tuple(tuple(unit_vector(slot=index)) for index in range(len(records)))


def _patch_gateway(monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway) -> None:
    """Swap the injected gateway without rebuilding the corpus/env fakes."""
    monkeypatch.setattr(index_command, "embed_corpus", _fake_embed)
    monkeypatch.setattr(
        TEIEmbedder,
        "embed",
        lambda self, texts: tuple(tuple(unit_vector(slot=index)) for index in range(len(texts))),
    )
    monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)


def _patch_index_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway: FakeGateway,
    *,
    embedder_ready: bool = True,
) -> None:
    """Point the index command at the synthetic corpus with fakes injected."""
    _set_synthetic_env(tmp_path, monkeypatch)
    _patch_gateway(monkeypatch, gateway)

    def _info(self: object) -> dict[str, object]:
        del self
        if not embedder_ready:
            raise WeaviateUnavailableError("embedding service unreachable")
        return {"model_id": EMBEDDING_MODEL_ID}

    monkeypatch.setattr(TEIEmbedder, "info", _info)


def _manifest_path(tmp_path: Path) -> Path:
    """The per-test pinned manifest location."""
    return tmp_path / "manifest.json"


def test_command_roster_help_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every public command exposes help and exits 0 (roster contract)."""
    markers = {
        "ask": "healthcare-rag ask",
        "doctor": "healthcare-rag doctor",
        "index": "healthcare-rag index",
        "serve": "HTTP transport",
        "eval": "Deterministic offline evaluation core",
        "models": "healthcare-rag models",
    }
    for command, marker in markers.items():
        code, out, _err = _run_cli([command, "--help"], monkeypatch, capsys)
        assert code == 0
        assert marker in out


def test_doctor_json_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Doctor emits the versioned metadata payload, never corpus content."""
    _set_synthetic_env(tmp_path, monkeypatch)
    code, out, err = _run_cli(["doctor", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert payload["schema_version"] == "2.0"
    assert payload["app_mode"] == "auto"
    assert payload["ready"] is True
    assert payload["document_count"] == EXPECTED_TOTAL
    assert payload["checks"]["corpus"]["object_count"] == EXPECTED_TOTAL
    assert "synthetic" not in out


def test_ask_one_shot_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ask abstains without Weaviate and short-circuits an urgent query."""
    _set_synthetic_env(tmp_path, monkeypatch)
    code, out, _err = _run_cli(
        ["ask", "What adverse reactions are listed for Lipitor?"], monkeypatch, capsys
    )
    assert code == 0
    assert "ABSTAIN [retrieval_unavailable]" in out
    code, out, _err = _run_cli(
        ["ask", "I took too many metformin tablets and feel faint"], monkeypatch, capsys
    )
    assert code == 0
    assert "URGENT_REDIRECT [urgent_medical_situation]" in out


def test_serve_delegates_to_http_entry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``serve`` dispatches to the HTTP transport entry point."""
    del capsys
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_http_main(argv: list[str]) -> None:
        calls.append((tuple(argv), {}))

    monkeypatch.setattr("healthcare_rag.cli.http.main", _fake_http_main)
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "serve", "--port", "8102"])
    interactive.main()
    assert calls == [(("--port", "8102"), {})]


def test_index_creates_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One index run creates + verifies; a second run is a verified no-op."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    manifest = str(_manifest_path(tmp_path))
    first, out, err = _run_cli(
        ["index", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert first == 0, err
    payload = json.loads(out)
    assert payload["status"] == "ok"
    assert payload["created_collection"] is True
    assert payload["rebuilt_manifest"] is True
    assert payload["upserted"] == EXPECTED_TOTAL
    assert payload["verified_count"] == EXPECTED_TOTAL
    assert payload["checksum_verified"] is True
    assert payload["products"] == EXPECTED_PRODUCTS
    assert gateway.count_objects() == EXPECTED_TOTAL

    second, out, _err = _run_cli(
        ["index", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert second == 0
    payload = json.loads(out)
    assert payload["created_collection"] is False
    assert payload["rebuilt_manifest"] is False
    assert payload["pruned"] == 0
    assert payload["verified_count"] == EXPECTED_TOTAL


def test_index_reset_rebuilds_manifest_and_prunes_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--reset`` rebuilds the manifest and prunes stale objects."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    manifest = str(_manifest_path(tmp_path))
    assert _run_cli(["index", "--manifest", manifest], monkeypatch, capsys)[0] == 0
    stale_id = "f" * 24
    gateway.objects[evidence_uuid(stale_id)] = (
        {"evidence_id": stale_id, "product": "lipitor"},
        tuple(unit_vector()),
    )
    code, out, _err = _run_cli(
        ["index", "--reset", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["rebuilt_manifest"] is True
    assert payload["reset"] is True
    assert payload["pruned"] == 1
    assert payload["verified_count"] == EXPECTED_TOTAL
    assert gateway.count_objects() == EXPECTED_TOTAL


def test_index_failure_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Embedding-down and count-mismatch both fail closed with exit 1."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway, embedder_ready=False)
    manifest = str(_manifest_path(tmp_path))
    code, out, err = _run_cli(
        ["index", "--mode", "hybrid", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 1
    assert out == ""
    assert "error: embedding service unreachable" in err
    assert not _manifest_path(tmp_path).exists()
    assert gateway.objects == {}

    gateway = FakeGateway(drop_upserts=1)
    _patch_gateway(monkeypatch, gateway)
    monkeypatch.setattr(
        TEIEmbedder,
        "info",
        lambda self: {"model_id": EMBEDDING_MODEL_ID},
    )
    code, out, err = _run_cli(
        ["index", "--mode", "hybrid", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 1
    assert out == ""
    assert "error:" in err
    assert "Traceback" not in err
    assert not _manifest_path(tmp_path).exists()


def test_index_text_output_is_concise_and_content_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The concise text rendering carries verified counts, never corpus text."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    code, out, _err = _run_cli(
        ["index", "--manifest", str(_manifest_path(tmp_path))], monkeypatch, capsys
    )
    assert code == 0
    assert "index: ok" in out
    assert "verified: 6 checksum_verified: True" in out
    assert "synthetic" not in out
    assert "storage information" not in out.casefold()
