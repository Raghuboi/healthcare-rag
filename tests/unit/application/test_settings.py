"""Settings migration, generator validation, and query-planning contract tests."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

import healthcare_rag.settings as settings_module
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
    assert settings.docs_dir == tmp_path / "monographs"
    assert settings.generator == "extractive"
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.retrieval_limit == 4


def test_query_planning_defaults_are_full_and_bounded() -> None:
    settings = Settings()
    assert settings.query_planning == "full"
    assert settings.query_planning_candidate_depth == 20
    assert settings.query_planning_variant_weight == 0.25
    assert settings.query_planning_rrf_k == 60


def test_query_planning_variant_weight_is_finite_and_bounded() -> None:
    assert Settings(query_planning_variant_weight=1.0).query_planning_variant_weight == 1.0
    for value in (0.0, -0.25, math.inf, math.nan):
        with pytest.raises(ValidationError):
            Settings(query_planning_variant_weight=value)
