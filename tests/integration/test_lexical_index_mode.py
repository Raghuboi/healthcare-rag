"""Hermetic CLI-level tests for the lexical (BM25) index mode.

``--mode lexical`` builds sparse-only with no embedding service, ``auto``
probes once and degrades with a reason, ``hybrid`` fails closed (exit 1) when
the embedding service is down or wrong.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from healthcare_rag.config import REASON_EMBEDDING_UNHEALTHY
from healthcare_rag.retrieval import indexing as index_command
from healthcare_rag.retrieval.embedding import EMBEDDING_MODEL_ID, TEIEmbedder
from healthcare_rag.retrieval.fingerprints import evidence_uuid
from healthcare_rag.retrieval.indexing import (
    COLLECTION_NAME,
    IndexCancelledError,
    WeaviateIndexConfig,
    WeaviateUnavailableError,
)
from tests.fixtures import FakeGateway, build_synthetic_corpus, unit_vector

EXPECTED_TOTAL = 6
EXPECTED_PRODUCTS = {"lipitor": 2, "luxturna": 2, "metformin": 2}


def _explode_network(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("lexical index must not contact the network")


def _failing_info(message: str) -> object:
    return lambda self: (_ for _ in ()).throw(WeaviateUnavailableError(message))


def _fake_embed(self: object, texts: list[str]) -> tuple[tuple[float, ...], ...]:
    del self
    return tuple(tuple(unit_vector(slot=index)) for index in range(len(texts)))


def _setup(tmp_path, monkeypatch, gateway=None, hybrid=False) -> tuple[FakeGateway, str]:
    paths = build_synthetic_corpus(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("DOCS_DIR", str(paths.docs_dir))
    gateway = gateway or FakeGateway()
    monkeypatch.setattr("healthcare_rag.retrieval.weaviate.build_gateway", lambda config: gateway)
    if hybrid:
        monkeypatch.setattr(TEIEmbedder, "info", lambda self: {"model_id": EMBEDDING_MODEL_ID})
        monkeypatch.setattr(TEIEmbedder, "embed", _fake_embed)
    else:
        monkeypatch.setattr("urllib.request.urlopen", _explode_network)
    return gateway, str(tmp_path / "index-manifest.json")


def _run_index(argv: list[str], capsys) -> tuple[int, str, str]:
    code = index_command.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run_json_mode(mode, manifest, capsys, *, reset=False) -> tuple[int, dict[str, object], str]:
    argv = ["--mode", mode, "--format", "json", "--manifest", manifest]
    if reset:
        argv.append("--reset")
    code, out, err = _run_index(argv, capsys)
    return code, json.loads(out), err


def _run_fail(mode, manifest, capsys) -> tuple[int, str, str]:
    return _run_index(["--mode", mode, "--format", "json", "--manifest", manifest], capsys)


def test_lexical_builds_idempotent_and_prunes_orphans(tmp_path, monkeypatch, capsys) -> None:
    gateway, manifest = _setup(tmp_path, monkeypatch)
    code, payload, err = _run_json_mode("lexical", manifest, capsys)
    assert code == 0 and payload["status"] == "ok" and payload["mode"] == "lexical", err
    assert payload["embedding_available"] is False and payload["degradation"] is None
    assert payload["created_collection"] is True and payload["rebuilt_manifest"] is True
    assert payload["upserted"] == EXPECTED_TOTAL and payload["verified_count"] == EXPECTED_TOTAL
    assert payload["vector_coverage_verified"] is None and payload["embedding_model_id"] is None
    assert payload["products"] == EXPECTED_PRODUCTS
    assert gateway.count_objects() == EXPECTED_TOTAL
    assert all(vector is None for _props, vector in gateway.objects.values())
    raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
    assert raw["mode"] == "lexical" and "embedding" not in raw and "vector_checksum" not in raw

    assert _run_index(["--mode", "lexical", "--manifest", manifest], capsys)[0] == 0
    code, payload, err = _run_json_mode("lexical", manifest, capsys)
    assert code == 0 and payload["rebuilt_manifest"] is False, err
    assert payload["created_collection"] is False and payload["pruned"] == 0
    assert payload["verified_count"] == EXPECTED_TOTAL and gateway.count_objects() == EXPECTED_TOTAL

    stale_id = "f" * 24
    gateway.objects[evidence_uuid(stale_id)] = ({"evidence_id": stale_id}, None)
    # A reuse reconcile prunes the orphan; a reset drops the collection
    # first, so pruning is only exercised on the reuse path.
    code, payload, err = _run_json_mode("lexical", manifest, capsys)
    assert code == 0 and payload["rebuilt_manifest"] is False, err
    assert payload["pruned"] == 1 and payload["verified_count"] == EXPECTED_TOTAL
    assert gateway.count_objects() == EXPECTED_TOTAL
    assert evidence_uuid(stale_id) not in gateway.objects

    gateway.objects[evidence_uuid(stale_id)] = ({"evidence_id": stale_id}, None)
    code, payload, err = _run_json_mode("lexical", manifest, capsys, reset=True)
    assert code == 0 and payload["reset"] is True and payload["rebuilt_manifest"] is True, err
    assert payload["created_collection"] is True and payload["pruned"] == 0
    assert payload["verified_count"] == EXPECTED_TOTAL
    assert gateway.count_objects() == EXPECTED_TOTAL
    assert evidence_uuid(stale_id) not in gateway.objects


def test_hybrid_strict_unchanged_and_no_silent_mode_switch(tmp_path, monkeypatch, capsys) -> None:
    gateway, manifest = _setup(tmp_path, monkeypatch, hybrid=True)
    code, payload, err = _run_json_mode("hybrid", manifest, capsys)
    assert (code, payload["mode"], payload["embedding_available"]) == (0, "hybrid", True), err
    assert payload["degradation"] is None
    assert (
        payload["vector_coverage_verified"] is True and payload["verified_count"] == EXPECTED_TOTAL
    )
    raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
    assert raw["mode"] == "hybrid" and "embedding" in raw and "vector_checksum" not in raw
    assert raw["embedding"]["identity"]["model_id"] == EMBEDDING_MODEL_ID

    code, payload, err = _run_json_mode("hybrid", manifest, capsys)
    meta = payload["rebuilt_manifest"], payload["created_collection"], payload["pruned"]
    assert code == 0 and meta == (False, False, 0), err

    code, payload, err = _run_json_mode("lexical", manifest, capsys)
    assert (code, payload["mode"], payload["rebuilt_manifest"]) == (0, "lexical", True), err
    assert payload["vector_coverage_verified"] is None
    assert all(vector is None for _props, vector in gateway.objects.values())

    code, text, err = _run_index(["--mode", "hybrid", "--manifest", manifest], capsys)
    assert (
        code == 0 and "index: ok" in text and "verified: 6 vector_coverage_verified: True" in text
    )
    assert "synthetic" not in text and "storage information" not in text.casefold()


def test_auto_falls_back_to_lexical_with_bounded_probe_and_reason(
    tmp_path, monkeypatch, capsys
) -> None:
    _gateway, manifest = _setup(tmp_path, monkeypatch)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _failing_urlopen(*_args: object, **_kwargs: object) -> object:
        calls.append((_args, _kwargs))
        raise urllib.error.URLError("embedding service down")

    monkeypatch.setattr("urllib.request.urlopen", _failing_urlopen)
    code, payload, err = _run_json_mode("auto", manifest, capsys)
    assert code == 0 and payload["mode"] == "lexical", err
    assert payload["degradation"] == REASON_EMBEDDING_UNHEALTHY
    assert len(calls) == 2

    code, text, err = _run_index(["--mode", "auto", "--manifest", manifest], capsys)
    assert code == 0 and "mode=lexical" in text and "retrieval: bm25" in text, err
    assert f"degradation: {REASON_EMBEDDING_UNHEALTHY}" in text

    blank_gateway, blank_manifest = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("EMBEDDING_BASE_URL", "")
    code, payload, err = _run_json_mode("auto", blank_manifest, capsys)
    assert code == 0 and payload["mode"] == "lexical", err
    meta = payload["embedding_available"], payload["degradation"]
    assert meta == (False, REASON_EMBEDDING_UNHEALTHY)
    assert all(vector is None for _props, vector in blank_gateway.objects.values())


def test_hybrid_down_or_wrong_fails_closed_exit_1(tmp_path, monkeypatch, capsys) -> None:
    gateway, manifest = _setup(tmp_path, monkeypatch, hybrid=True)
    monkeypatch.setattr(TEIEmbedder, "info", _failing_info("embedding service unreachable"))
    code, out, err = _run_fail("hybrid", manifest, capsys)
    assert code == 1 and out == "" and "error: embedding service unreachable" in err
    assert "Traceback" not in err and not Path(manifest).exists() and gateway.objects == {}

    monkeypatch.setattr(TEIEmbedder, "info", lambda self: {"model_id": "some-other-model"})
    code, _out, err = _run_fail("hybrid", manifest, capsys)
    assert code == 1
    assert "error: embedding service reports an unexpected model identity" in err
    assert not Path(manifest).exists() and gateway.objects == {}

    _setup(tmp_path, monkeypatch, hybrid=True, gateway=FakeGateway(drop_upserts=1))
    code, out, err = _run_fail("hybrid", manifest, capsys)
    assert code == 1 and out == "" and "error:" in err and "Traceback" not in err
    assert not Path(manifest).exists()


def test_lexical_cancellation_propagates_without_partial_state(tmp_path, monkeypatch) -> None:
    gateway, _ = _setup(tmp_path, monkeypatch)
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
    assert not manifest.exists() and gateway.objects == {}


def test_lexical_verify_detects_property_drift(tmp_path, monkeypatch, capsys) -> None:
    gateway, manifest = _setup(
        tmp_path, monkeypatch, gateway=FakeGateway(drop_property="chunk_text")
    )
    code, out, err = _run_fail("lexical", manifest, capsys)
    assert code == 1 and out == ""
    assert "properties disagree" in err and "Traceback" not in err
    assert not Path(manifest).exists()
    assert COLLECTION_NAME in gateway.created_collections
