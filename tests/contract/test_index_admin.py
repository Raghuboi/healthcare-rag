"""Local BM25 doctor command contracts: settings-driven profile, versioned schema, commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from healthcare_rag.cli.health import (
    build_health_payload,
    parse_health_payload,
    parse_smoke_payload,
)
from healthcare_rag.cli.index_admin import doctor_payload, main
from healthcare_rag.settings import Settings
from tests.support.paths import REPO_ROOT


def test_doctor_fails_closed_on_missing_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(REPO_ROOT / "data" / "missing-data-dir"))
    monkeypatch.setenv("DOCS_DIR", str(REPO_ROOT / "docs" / "missing-docs-dir"))
    payload = doctor_payload()
    assert payload["prepared"] is False
    assert payload["corpus_present"] is False
    assert payload["corpus_fingerprint"] is None
    assert payload["evidence_count"] == 0
    assert payload["product_chunk_counts"] == {}
    # Profile and model stay truthful even when the corpus is degraded.
    assert payload["profile"] == Settings().retrieval_profile
    index_section = cast("dict[str, object]", payload["index"])
    assert index_section["status"] == "unprepared"
    readiness_section = cast("dict[str, object]", payload["readiness"])
    assert readiness_section["ready"] is False


def test_doctor_json_command_is_content_safe(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["prepared"] is True
    assert "query" not in payload


def test_doctor_reports_the_settings_driven_profile() -> None:
    payload = doctor_payload()
    # The active profile comes from Settings, never a literal: today the
    # Settings default is the semantic hybrid profile (never the old
    # "local-bm25" label, which now survives only as the lexical index
    # backend name).
    assert payload["profile"] == Settings().retrieval_profile == "weaviate-hybrid-reranked-v1"
    assert payload["profile"] != "local-bm25"
    assert payload["profile_fingerprint"] == Settings().build_retrieval_profile().fingerprint
    assert payload["profile_query_planning_mode"] == Settings().query_planning


class _FakeProfile:
    """Minimal profile contract double with a fixed fingerprint."""

    fingerprint = "a" * 64


class _FakeSettings:
    """Settings-shaped double whose retrieval_profile is a future profile id."""

    data_dir = Path("/nonexistent-data")
    docs_dir = Path("/nonexistent-docs")
    retrieval_profile = "semantic-profile-v9"
    semantic_safety_enabled = False
    query_planning = "full"
    generator = "extractive"
    openai_api_key = None
    openai_model = "gpt-4o-mini"
    semantic_safety_enabled = False
    embedding_service_url = None
    weaviate_index_manifest = None

    def build_retrieval_profile(self) -> _FakeProfile:
        return _FakeProfile()

    def build_weaviate_index_config(self) -> object:
        raise AssertionError("unreachable for the fake profile")


def test_doctor_profile_label_flows_from_settings_not_a_literal() -> None:
    # A future profile id reported by Settings must flow straight through the
    # serializer with no hardcoded label and no fallback.
    payload = build_health_payload(cast(Settings, _FakeSettings())).model_dump(mode="json")
    assert payload["profile"] == "semantic-profile-v9"
    assert payload["profile_fingerprint"] == "a" * 64
    assert payload["prepared"] is False
    assert payload["readiness"]["ready"] is False


def test_doctor_payload_is_the_versioned_health_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from healthcare_rag.cli import health as health_module
    from healthcare_rag.cli.health import WeaviateInfo

    monkeypatch.setattr(
        health_module,
        "_probe_weaviate",
        lambda settings, expected_count=None: WeaviateInfo(
            connected=False,
            object_count=None,
            note="weaviate unreachable (see docs/operations.md)",
        ),
    )
    payload = doctor_payload()
    envelope = parse_health_payload(payload)
    assert envelope.schema_version == "1.0"
    assert envelope.service.application_version == "0.2.0"
    assert envelope.service.envelope_schema_version == "1.0"
    assert envelope.corpus_fingerprint is not None
    assert envelope.index_fingerprint is not None
    assert envelope.index.backend == "weaviate-hybrid"
    assert envelope.index.weaviate.connected is False
    assert envelope.index.weaviate.object_count is None
    assert envelope.model.kind == "extractive"
    assert envelope.model.status == "ready"
    # Semantic-profile readiness requires the live semantic stack: with the
    # Weaviate probe reporting disconnected, the index stage (and therefore
    # the derived ready verdict) is explicitly unprepared — never a lexical
    # fallback, never a silent "ready".
    assert envelope.semantic_safety_enabled is True
    assert envelope.readiness.ready is False
    assert envelope.readiness.checks.corpus is True
    assert envelope.readiness.checks.index is False
    assert envelope.readiness.checks.model is True
    assert set(envelope.products) == {"lipitor", "luxturna", "metformin"}
    lipitor = envelope.products["lipitor"]
    assert lipitor.chunk_count == 119
    assert len(lipitor.source_revision) == 16
    assert len(lipitor.source_sha256) == 64
    assert set(envelope.product_chunk_counts) == {"lipitor", "luxturna", "metformin"}


def test_health_schema_rejects_unknown_fields_and_wrong_version() -> None:
    payload = doctor_payload()
    with pytest.raises(ValueError, match="evidence_text"):
        parse_health_payload({**payload, "evidence_text": "raw chunk text"})
    with pytest.raises(ValueError, match="schema_version"):
        parse_health_payload({**payload, "schema_version": "9.9"})


def test_doctor_fails_closed_on_invalid_profile_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RETRIEVAL_PROFILE", "no-such-profile-v9")
    assert main(["doctor", "--format", "json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert "Traceback" not in captured.err
    assert "input_value" not in captured.err


def test_index_status_prints_the_same_versioned_payload(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["index", "status", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert parse_health_payload(payload).schema_version == "1.0"
    assert payload["profile"] == Settings().retrieval_profile


def test_index_reconcile_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert main(["index", "reconcile"]) == 0
    monkeypatch.setenv("DATA_DIR", str(REPO_ROOT / "data" / "missing-data-dir"))
    monkeypatch.setenv("DOCS_DIR", str(REPO_ROOT / "docs" / "missing-docs-dir"))
    assert main(["index", "reconcile"]) == 1


def test_service_smoke_returns_content_free_metadata(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["service", "smoke", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    smoke = parse_smoke_payload(payload)
    assert smoke.schema_version == "1.0"
    assert smoke.status == "ok"
    assert smoke.disposition in {"answer", "clarify", "abstain", "refuse", "urgent_redirect"}
    assert smoke.reason
    assert smoke.elapsed_ms >= 0
    # The probe never emits query, message, or evidence text.
    assert set(payload) == {
        "schema_version",
        "status",
        "disposition",
        "reason",
        "elapsed_ms",
        "note",
    }


def test_service_smoke_fails_closed_on_missing_corpus(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATA_DIR", str(REPO_ROOT / "data" / "missing-data-dir"))
    monkeypatch.setenv("DOCS_DIR", str(REPO_ROOT / "docs" / "missing-docs-dir"))
    assert main(["service", "smoke", "--format", "json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
