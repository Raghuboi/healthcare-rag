"""CLI final-response rendering tests."""

import sys

import pytest

from healthcare_rag.cli.interactive import _render, _run_query, main
from healthcare_rag.domain.outcomes import Refused
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.settings import Settings


def test_render_non_answer() -> None:
    response = Refused(
        correlation_id="test-correlation",
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        message="Refused.",
    )
    assert _render(response) == "REFUSE [personalized_medical_advice]\nRefused."


@pytest.mark.asyncio
async def test_run_query_returns_final_response() -> None:
    response = await _run_query(
        "I took too many metformin tablets and feel faint", Settings(generator="extractive")
    )
    assert response.disposition is Disposition.URGENT_REDIRECT


def test_main_one_shot(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        sys, "argv", ["healthcare-rag", "I took too many metformin tablets and feel faint"]
    )
    main()
    assert "URGENT_REDIRECT [urgent_medical_situation]" in capsys.readouterr().out
