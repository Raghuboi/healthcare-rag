"""Local BM25 doctor command contracts: settings-driven profile, versioned schema, commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from healthcare_rag.cli.health import (
    parse_health_payload,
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
    assert payload["profile"] == Settings().retrieval_profile
    index_section = cast("dict[str, object]", payload["index"])
    assert index_section["status"] == "unprepared"
    readiness_section = cast("dict[str, object]", payload["readiness"])
    assert readiness_section["ready"] is False


def test_doctor_reports_the_settings_driven_profile() -> None:
    payload = doctor_payload()
    assert payload["profile"] == Settings().retrieval_profile == "weaviate-hybrid-v1"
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


def test_index_status_prints_the_same_versioned_payload(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index", "status", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert parse_health_payload(payload).schema_version == "1.1"
    assert payload["profile"] == Settings().retrieval_profile


def test_index_reconcile_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert main(["index", "reconcile"]) == 0
    monkeypatch.setenv("DATA_DIR", str(REPO_ROOT / "data" / "missing-data-dir"))
    monkeypatch.setenv("DOCS_DIR", str(REPO_ROOT / "docs" / "missing-docs-dir"))
    assert main(["index", "reconcile"]) == 1
