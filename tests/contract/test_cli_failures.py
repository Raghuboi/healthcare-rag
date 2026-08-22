"""CLI process-boundary failure contract tests (Plan 004)."""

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


def test_configuration_error_remains_safe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "--generator", "openai", "Lipitor storage"])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="Configuration error"):
        cli_module.main()
    captured = capsys.readouterr()
    assert "Lipitor storage" not in captured.out


def test_missing_corpus_fails_startup_with_typed_operational_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Plan 006: a missing/stale corpus is a startup failure, not a request-time
    # abstention. The typed CorpusUnavailable surfaces at the process boundary
    # as a content-free technical failure (Plan 004 contract).
    monkeypatch.setenv("DATA_DIR", "/nonexistent-data-dir")
    monkeypatch.setenv("DOCS_DIR", "/nonexistent-docs-dir")
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "How should Lipitor be stored?"])
    with pytest.raises(SystemExit) as info:
        cli_module.main()
    assert info.value.code != 0
    message = str(info.value.code)
    assert "technical" in message.lower() or "internal" in message.lower()
    captured = capsys.readouterr()
    assert "ABSTAIN" not in captured.out
    assert "CorpusUnavailable" in caplog.text
