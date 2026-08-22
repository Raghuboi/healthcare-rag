"""Local retrieval and extractive generation integration tests (canonical-only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever, load_local_corpus
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.settings import Settings
from tests.support.corpus import build_synthetic_corpus


@pytest.mark.asyncio
async def test_bundled_corpus_answers_without_network() -> None:
    async with ApplicationRuntime(Settings(generator="extractive")) as runtime:
        response = await runtime.service.answer(
            UserRequest(
                query="What adverse reactions are listed for Lipitor?",
                correlation_id="integration-test",
            )
        )
    assert response.disposition is Disposition.ANSWER
    assert response.evidence
    assert all(item.product.value == "lipitor" for item in response.evidence)


@pytest.mark.asyncio
async def test_retriever_reads_canonical_migration_envelope(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    evidence = await LocalBM25Retriever(index, limit=4).retrieve(
        "storage information", (Product.LIPITOR,)
    )
    assert evidence
    canonical_ids = {
        record["chunk_id"]
        for record in json.loads(paths.data_dir.joinpath("chunks_lipitor.json").read_text())[
            "chunks"
        ]
    }
    assert evidence[0].evidence_id in canonical_ids


@pytest.mark.asyncio
async def test_runtime_request_path_does_no_corpus_file_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with ApplicationRuntime(Settings(generator="extractive")) as runtime:

        def _forbid_reads(*_args: object, **_kwargs: object) -> str:
            raise AssertionError("request path performed corpus file I/O")

        monkeypatch.setattr(Path, "read_text", _forbid_reads)
        monkeypatch.setattr(Path, "read_bytes", _forbid_reads)
        response = await runtime.service.answer(
            UserRequest(
                query="How should Lipitor be stored?",
                correlation_id="no-reads-test",
            )
        )
    assert response.disposition is Disposition.ANSWER
    assert response.evidence


@pytest.mark.asyncio
async def test_service_with_prepared_index_answers(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    app = RagApplicationService(
        SafetyPolicy(),
        LocalBM25Retriever(index, limit=4),
        ExtractiveAnswerGenerator(),
    )
    response = await app.answer(
        UserRequest(
            query="What adverse reactions are listed for Lipitor?",
            correlation_id="prepared-index-test",
        )
    )
    assert response.disposition is Disposition.ANSWER
