"""ApplicationRuntime canonical-only startup tests: typed corpus failures, single index build."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.local_bm25 import load_local_corpus
from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings
from tests.support.corpus import build_synthetic_corpus


def _settings(data_dir: Path, docs_dir: Path) -> Settings:
    return Settings(generator="extractive", data_dir=data_dir, docs_dir=docs_dir)


@pytest.mark.asyncio
async def test_startup_missing_corpus_raises_typed_error(tmp_path: Path) -> None:
    runtime = ApplicationRuntime(_settings(tmp_path / "data", tmp_path / "docs"))
    with pytest.raises(CorpusUnavailable):
        await runtime.start()


@pytest.mark.asyncio
async def test_startup_stale_corpus_raises_typed_error(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    canonical = paths.data_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    runtime = ApplicationRuntime(_settings(paths.data_dir, paths.docs_dir))
    with pytest.raises(CorpusUnavailable):
        await runtime.start()


@pytest.mark.asyncio
async def test_startup_legacy_rows_rejected(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(
        json.dumps([{"id": 0, "text": "legacy", "contextualized": "legacy"}])
    )
    runtime = ApplicationRuntime(_settings(paths.data_dir, paths.docs_dir))
    with pytest.raises(CorpusUnavailable):
        await runtime.start()


@pytest.mark.asyncio
async def test_runtime_builds_index_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = build_synthetic_corpus(tmp_path)
    calls = 0

    def counting_load(data_dir: Path, docs_dir: Path):
        nonlocal calls
        calls += 1
        return load_local_corpus(data_dir, docs_dir)

    monkeypatch.setattr("healthcare_rag.bootstrap.load_local_corpus", counting_load)
    runtime = ApplicationRuntime(_settings(paths.data_dir, paths.docs_dir))
    await runtime.start()
    await runtime.start()  # idempotent restart must not rebuild
    assert calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_runtime_service_surfaces_prepared_retriever(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    runtime = ApplicationRuntime(_settings(paths.data_dir, paths.docs_dir))
    await runtime.start()
    try:
        assert runtime.service._retriever is not None
    finally:
        await runtime.close()
