"""CLI process-boundary failure contract tests."""

import sys

import pytest

import healthcare_rag.cli.interactive as cli_module


def test_unexpected_defect_prints_generic_failure_and_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def boom(query: str, settings: object) -> None:
        del query, settings
        raise RuntimeError("SECRET_QUERY_LEAK_TOKEN")

    monkeypatch.setattr("healthcare_rag.cli.interactive._run_query", boom)
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "how is Lipitor stored"])
    with pytest.raises(SystemExit) as info:
        cli_module.main()
    assert info.value.code != 0
    message = str(info.value.code)
    assert "technical" in message.lower() or "internal" in message.lower()
    assert "SECRET_QUERY_LEAK_TOKEN" not in message


def test_unexpected_defect_logs_type_only_without_content(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:

    def boom(query: str, settings: object) -> None:
        del query, settings
        raise RuntimeError("SECRET_QUERY_LEAK_TOKEN")

    monkeypatch.setattr("healthcare_rag.cli.interactive._run_query", boom)
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "how is Lipitor stored"])
    with pytest.raises(SystemExit):
        cli_module.main()
    assert "RuntimeError" in caplog.text
    assert "SECRET_QUERY_LEAK_TOKEN" not in caplog.text
