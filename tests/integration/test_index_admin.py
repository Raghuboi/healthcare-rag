"""Local BM25 doctor command contracts: settings-driven profile, versioned schema, commands."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from healthcare_rag.cli.index_admin import doctor_payload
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




