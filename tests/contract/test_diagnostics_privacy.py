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
    build_health_payload,
    parse_health_payload,
    parse_smoke_payload,
)
from healthcare_rag.cli.index_admin import doctor_payload, main
from healthcare_rag.settings import Settings
from tests.support.paths import REPO_ROOT

#: The exact, exhaustive top-level key set of the versioned health payload.
#: Any new key is a reviewed schema change, not a silent addition.
#: ``degradation`` was added by F015 as an additive, backward-compatible
#: extension (profile + degraded stages, content-free notes only).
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

#: Words that exist in the packaged corpus text and in user-visible queries.
#: Their absence from diagnostics output proves content never crosses the
#: boundary.
CORPUS_TEXT_MARKERS = ("tablet", "Varennes", "How should")


def _dumped(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True)


def test_doctor_payload_is_an_exhaustive_metadata_whitelist() -> None:
    payload = doctor_payload()
    assert set(payload) == EXPECTED_HEALTH_KEYS
    # The strict parse is the machine proof: the schema carries no field
    # that could hold corpus text, queries, prompts, or provider responses.
    parse_health_payload(payload)


def test_doctor_output_never_contains_corpus_text_or_queries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["doctor", "--format", "json"]) == 0
    dumped = capsys.readouterr().out
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in dumped
    # No raw-query field exists anywhere in the payload (the whitelist test
    # pins the key set; here we prove no query text either).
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
    # The model section reports configuration state, never the credential.
    model = parse_health_payload(json.loads(dumped)).model
    assert model.kind == "openai"
    assert model.status == "configured"


def test_doctor_text_output_is_content_free(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    dumped = capsys.readouterr().out
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in dumped
    assert "Traceback" not in dumped


def test_index_status_and_reconcile_output_are_content_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["index", "status", "--format", "json"]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert set(status_payload) == EXPECTED_HEALTH_KEYS
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in json.dumps(status_payload)

    assert main(["index", "reconcile"]) == 0
    reconcile_text = capsys.readouterr().out
    assert "tablet" not in reconcile_text
    assert "Traceback" not in reconcile_text


def test_service_smoke_never_emits_query_message_or_evidence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["service", "smoke", "--format", "json"]) == 0
    dumped = capsys.readouterr().out
    smoke = parse_smoke_payload(json.loads(dumped))
    # Exact whitelist: disposition/reason/timing only.
    assert set(json.loads(dumped)) == {
        "schema_version",
        "status",
        "disposition",
        "reason",
        "elapsed_ms",
        "note",
    }
    assert smoke.disposition in {"answer", "clarify", "abstain", "refuse", "urgent_redirect"}
    # The canned probe query, its answer text, and evidence never appear.
    for marker in (*CORPUS_TEXT_MARKERS, "Lipitor", "storage"):
        assert marker not in dumped


def test_degraded_doctor_still_never_leaks_content(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATA_DIR", str(REPO_ROOT / "data" / "missing-data-dir"))
    monkeypatch.setenv("DOCS_DIR", str(REPO_ROOT / "docs" / "missing-docs-dir"))
    assert main(["doctor", "--format", "json"]) == 0
    dumped = capsys.readouterr().out
    payload = parse_health_payload(json.loads(dumped))
    assert payload.prepared is False
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in dumped


def test_invalid_settings_error_is_content_free(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RETRIEVAL_PROFILE", "no-such-profile-v9")
    assert main(["doctor"]) == 2
    captured = capsys.readouterr()
    # Content-free failure: no traceback, no pydantic dump, no input values.
    assert "Traceback" not in captured.err
    assert "input_value" not in captured.err
    assert "errors.pydantic.dev" not in captured.err
    assert "error:" in captured.err


def test_unexpected_defect_is_generic_and_logs_type_only(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom(settings: object) -> object:
        del settings
        raise RuntimeError("SECRET_INTERNAL_TOKEN")

    monkeypatch.setattr("healthcare_rag.cli.index_admin.build_health_payload", boom)
    assert main(["doctor", "--format", "json"]) == 2
    captured = capsys.readouterr()
    assert "SECRET_INTERNAL_TOKEN" not in captured.err
    assert "Traceback" not in captured.err
    assert "unexpected technical failure" in captured.err
    assert "RuntimeError" in caplog.text
    assert "SECRET_INTERNAL_TOKEN" not in caplog.text


def test_degradation_block_is_content_free_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The degradation block carries profile + stage ids only, never content."""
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
    monkeypatch.setattr(health_module, "_probe_embedding", lambda settings: False)
    payload = build_health_payload(Settings())
    assert payload.degradation.profile == "weaviate-hybrid-reranked-v1"
    assert payload.degradation.degraded_stages == ("weaviate", "embedding")
    dumped = json.dumps(payload.model_dump(mode="json"), sort_keys=True)
    for marker in CORPUS_TEXT_MARKERS:
        assert marker not in dumped
    assert '"query"' not in dumped


def test_lexical_profile_reports_no_degraded_semantic_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lexical runtime depends on no semantic service: no degraded stages."""
    monkeypatch.setenv("RETRIEVAL_PROFILE", "lexical-baseline-v1")
    payload = build_health_payload(Settings())
    assert payload.degradation.profile == "lexical-baseline-v1"
    assert payload.degradation.degraded_stages == ()


def test_semantic_safety_hermetic_classifier_never_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without EMBEDDING_SERVICE_URL the classifier is hermetic: never degraded."""
    monkeypatch.delenv("EMBEDDING_SERVICE_URL", raising=False)
    payload = build_health_payload(Settings())
    assert "semantic_safety" not in payload.degradation.degraded_stages


def test_health_schema_text_fields_are_fixed_reviewed_strings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every str field in the schema is either a fixed note, a fingerprint,
    # an id, or a version — never free text. This test pins the notes so a
    # future change to user-facing copy is a reviewed schema change.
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
    payload = build_health_payload(Settings())
    assert payload.profile_note == (
        "the runtime serves exactly the profile Settings selects; "
        "lexical stays the explicit comparison and degraded profile"
    )
    assert payload.index.weaviate.note == "weaviate unreachable (see docs/operations.md)"
    assert payload.model.note == "deterministic extractive generator; no provider call"
