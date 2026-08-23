"""Settings migration, generator validation, and query-planning contract tests."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

import healthcare_rag.settings as settings_module
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings


def test_resource_defaults_are_resolved_when_settings_is_constructed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def resolve() -> Path:
        calls.append("corpus")
        return tmp_path

    monkeypatch.setattr(settings_module, "_corpus_root", resolve)
    settings = Settings(generator="extractive")
    assert calls == ["corpus", "corpus"]
    assert settings.data_dir == tmp_path
    assert settings.docs_dir == tmp_path / "sources"
    # Constructor defaults (merged from the former defaults test).
    assert settings.generator == "extractive"
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.retrieval_limit == 4


@pytest.mark.asyncio
async def test_unknown_generator_rejected_at_startup() -> None:
    runtime = ApplicationRuntime(Settings(generator="unknown"))
    with pytest.raises(ValueError, match="GENERATOR"):
        await runtime.start()


# ---------------------------------------------------------------------------
# bounded query-planning settings
# ---------------------------------------------------------------------------


def test_query_planning_defaults_are_full_and_bounded() -> None:
    settings = Settings()
    assert settings.query_planning == "full"
    assert settings.query_planning_candidate_depth == 20
    assert settings.query_planning_variant_weight == 0.25
    assert settings.query_planning_rrf_k == 60


def test_query_planning_mode_accepts_only_none_section_full() -> None:
    for mode in ("none", "section", "full"):
        assert Settings(query_planning=mode).query_planning == mode
    with pytest.raises(ValidationError):
        Settings(query_planning="semantic")


def test_query_planning_variant_weight_is_finite_and_bounded() -> None:
    assert Settings(query_planning_variant_weight=1.0).query_planning_variant_weight == 1.0
    for value in (0.0, -0.25, math.inf, math.nan):
        with pytest.raises(ValidationError):
            Settings(query_planning_variant_weight=value)


def test_query_planning_rrf_k_and_candidate_depth_are_positive() -> None:
    assert Settings(query_planning_rrf_k=60).query_planning_rrf_k == 60
    assert Settings(query_planning_candidate_depth=20).query_planning_candidate_depth == 20
    with pytest.raises(ValidationError):
        Settings(query_planning_rrf_k=0)
    with pytest.raises(ValidationError):
        Settings(query_planning_candidate_depth=0)
