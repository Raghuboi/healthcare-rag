"""CLI final-response rendering tests."""

import sys
from collections.abc import Iterator

import pytest

from healthcare_rag.cli.interactive import _interactive, _render, _run_query, main
from healthcare_rag.composition import Settings
from healthcare_rag.domain.models import AssistantResponse, Disposition, ReasonCode


def test_render_non_answer() -> None:
    response = AssistantResponse(
        correlation_id="test-correlation",
        disposition=Disposition.REFUSE,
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


@pytest.mark.asyncio
async def test_interactive_exits_without_dependency_calls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs: Iterator[str] = iter(["How much Lipitor should I take for me?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    await _interactive(Settings(generator="extractive"))
    output = capsys.readouterr().out
    assert "REFUSE [personalized_medical_advice]" in output
    assert "PRELIMINARY" not in output


@pytest.mark.asyncio
async def test_interactive_exits_cleanly_on_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_eof(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    await _interactive(Settings(generator="extractive"))


def test_main_one_shot(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["healthcare-rag", "I took too many metformin tablets and feel faint"],
    )
    main()
    assert "URGENT_REDIRECT [urgent_medical_situation]" in capsys.readouterr().out


def test_main_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "--generator", "openai", "Lipitor storage"])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="Configuration error"):
        main()


def test_main_keyboard_interrupt_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["healthcare-rag"])

    def interrupt(_awaitable: object) -> None:
        close = getattr(_awaitable, "close", None)
        if callable(close):
            close()
        raise KeyboardInterrupt

    monkeypatch.setattr("healthcare_rag.cli.interactive.asyncio.run", interrupt)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 130
