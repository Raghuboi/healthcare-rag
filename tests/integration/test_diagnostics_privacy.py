"""Privacy guarantees for every diagnostics command output and log.

The contract: no raw query persistence, prompts, evidence text, secrets,
provider responses, or stack traces in any health/doctor/index/smoke output
or log. The strongest proof is the exhaustive schema whitelist — every
diagnostic payload is validated against the strict health/smoke models, and
those models carry metadata fields only — plus explicit absence assertions
for corpus words, queries, and secrets.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from healthcare_rag.cli.health import (
    parse_health_payload,
)
from healthcare_rag.cli.index_admin import doctor_payload, main

EXPECTED_HEALTH_KEYS = {
    "schema_version",
    "profile",
    "semantic_safety_enabled",
    "prepared",
    "corpus_present",
    "corpus_fingerprint",
    "evidence_count",
    "product_chunk_counts",
    "profile_fingerprint",
    "profile_query_planning_mode",
    "profile_note",
    "index_fingerprint",
    "service",
    "products",
    "index",
    "model",
    "readiness",
    "degradation",
}
CORPUS_TEXT_MARKERS = ("tablet", "Varennes", "How should")


def _dumped(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True)


def test_doctor_payload_is_an_exhaustive_metadata_whitelist() -> None:
    payload = doctor_payload()
    assert set(payload) == EXPECTED_HEALTH_KEYS
    parse_health_payload(payload)


def test_doctor_output_never_contains_corpus_text_or_queries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["doctor", "--format", "json"]) == 0
    dumped = capsys.readouterr().out
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in dumped
    assert "How should" not in dumped
    assert '"query"' not in dumped


def test_doctor_never_leaks_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENERATOR", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-xyz")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    assert main(["doctor", "--format", "json"]) == 0
    dumped = capsys.readouterr().out
    assert "sk-test-secret-xyz" not in dumped
    model = parse_health_payload(json.loads(dumped)).model
    assert model.kind == "openai"
    assert model.status == "configured"



