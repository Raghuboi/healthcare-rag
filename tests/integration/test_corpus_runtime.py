"""ApplicationRuntime canonical-only startup tests: typed corpus failures, single index build."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings
from tests.support.corpus import build_synthetic_corpus


def _settings(data_dir: Path, docs_dir: Path) -> Settings:
    return Settings(
        generator="extractive",
        data_dir=data_dir,
        docs_dir=docs_dir,
        retrieval_profile="lexical-baseline-v1",
        semantic_safety_enabled=False,
    )


@pytest.mark.asyncio
async def test_startup_missing_corpus_raises_typed_error(tmp_path: Path) -> None:
    runtime = ApplicationRuntime(_settings(tmp_path / "data", tmp_path / "docs"))
    with pytest.raises(CorpusUnavailable):
        await runtime.start()


@pytest.mark.asyncio
async def test_startup_stale_corpus_raises_typed_error(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    runtime = ApplicationRuntime(_settings(paths.data_dir, paths.docs_dir))
    with pytest.raises(CorpusUnavailable):
        await runtime.start()
