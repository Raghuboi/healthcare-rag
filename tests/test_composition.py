"""Composition-root behavior tests."""

from pathlib import Path

import pytest

from healthcare_rag.adapters.generators import ExtractiveAnswerGenerator, OpenAIAnswerGenerator
from healthcare_rag.composition import Settings, build_application


def test_builds_extracting_application(tmp_path: Path) -> None:
    application = build_application(
        Settings(generator="extractive", data_dir=tmp_path, docs_dir=tmp_path)
    )
    assert isinstance(application._generator, ExtractiveAnswerGenerator)


def test_openai_generator_requires_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_application(Settings(generator="openai", openai_api_key=None))


def test_builds_openai_application() -> None:
    application = build_application(
        Settings(generator="openai", openai_api_key="test-key", openai_model="test-model")
    )
    assert isinstance(application._generator, OpenAIAnswerGenerator)


def test_rejects_unknown_generator() -> None:
    with pytest.raises(ValueError, match="GENERATOR"):
        build_application(Settings(generator="unknown"))
