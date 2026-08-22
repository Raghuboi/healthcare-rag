"""Local BM25 doctor command contracts."""

import json

import pytest

from healthcare_rag.cli.index_admin import doctor_payload, main
from tests.support.paths import REPO_ROOT


def test_doctor_reports_prepared_checkout_corpus() -> None:
    payload = doctor_payload()
    assert payload["prepared"] is True
    assert payload["corpus_present"] is True
    assert payload["corpus_fingerprint"] == (
        "5157308ee9da85f8587341ebb13d7ca4095f3f7db055d7d7c7913cea937d4716"
    )
    assert payload["evidence_count"] == 119 + 54
    assert payload["product_chunk_counts"] == {"lipitor": 119, "metformin": 54}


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


def test_doctor_text_command_reports_state(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "local BM25 corpus prepared: True" in output
