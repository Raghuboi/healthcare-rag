"""Settings migration and generator validation contract tests (Plan 004)."""

from pathlib import Path

import pytest

import healthcare_rag.settings as settings_module
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings


def test_settings_constructs_with_defaults() -> None:
    settings = Settings(generator="extractive")
    assert settings.generator == "extractive"
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.retrieval_limit == 4


def test_resource_defaults_are_resolved_when_settings_is_constructed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def resolve(kind: str) -> Path:
        calls.append(kind)
        return tmp_path

    monkeypatch.setattr(settings_module, "_corpus_path", resolve)
    settings = Settings(generator="extractive")
    assert calls == ["data", "docs"]
    assert settings.data_dir == tmp_path
    assert settings.docs_dir == tmp_path


@pytest.mark.asyncio
async def test_unknown_generator_rejected_at_startup() -> None:
    runtime = ApplicationRuntime(Settings(generator="unknown"))
    with pytest.raises(ValueError, match="GENERATOR"):
        await runtime.start()
