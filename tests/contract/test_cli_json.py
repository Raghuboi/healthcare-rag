"""CLI ``--format json`` contract: stable envelope on stdout, text default unchanged."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator

import pytest

from healthcare_rag.cli.interactive import _emit, main
from healthcare_rag.domain.outcome_envelope import parse_envelope
from healthcare_rag.domain.outcomes import Refused
from healthcare_rag.domain.reasons import ReasonCode


def test_emit_json_is_the_versioned_envelope() -> None:
    response = Refused(
        correlation_id="test-correlation",
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        message="Refused.",
    )
    payload = json.loads(_emit(response, "json"))
    envelope = parse_envelope(payload)
    assert envelope.disposition.value == "refuse"
    assert envelope.reason.value == "personalized_medical_advice"
    assert envelope.message == "Refused."
    assert "evidence" not in payload


def test_main_one_shot_json_prints_parseable_envelope(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["healthcare-rag", "--format", "json", "How should Lipitor be stored?"],
    )
    main()
    payload = json.loads(capsys.readouterr().out)
    envelope = parse_envelope(payload)
    assert envelope.disposition.value == "answer"
    assert envelope.reason.value == "grounded_answer"
    assert envelope.schema_version == "1.0"
    assert len(envelope.evidence) >= 1  # type: ignore[union-attr]


def test_main_json_urgent_envelope_has_no_evidence(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["healthcare-rag", "--format", "json", "I took too many metformin tablets and feel faint"],
    )
    main()
    payload = json.loads(capsys.readouterr().out)
    envelope = parse_envelope(payload)
    assert envelope.disposition.value == "urgent_redirect"
    assert "evidence" not in payload


def test_main_json_configuration_error_still_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["healthcare-rag", "--format", "json", "--generator", "openai", "Lipitor storage"],
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="Configuration error"):
        main()


def test_interactive_json_emits_one_envelope_per_response(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from healthcare_rag.cli.interactive import _interactive
    from healthcare_rag.settings import Settings

    inputs: Iterator[str] = iter(["How much Lipitor should I take for me?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    import asyncio

    asyncio.run(_interactive(Settings(generator="extractive"), "json"))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("{")]
    assert len(lines) == 1
    envelope = parse_envelope(json.loads(lines[0]))
    assert envelope.disposition.value == "refuse"
    assert envelope.reason.value == "personalized_medical_advice"
