"""Local BM25 doctor command contracts."""

import json

import pytest

from healthcare_rag.cli.index_admin import doctor_payload, main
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


def test_doctor_json_command_is_content_safe(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["prepared"] is True
    assert "query" not in payload
