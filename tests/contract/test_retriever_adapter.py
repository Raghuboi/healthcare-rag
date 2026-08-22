"""Local BM25 adapter tests: canonical evidence, no request-time file I/O, typed faults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.local_bm25 import (
    LocalBM25Retriever,
    load_local_corpus,
)
from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.domain.products import Product
from tests.support.corpus import build_synthetic_corpus


@pytest.mark.asyncio
async def test_adapter_returns_canonical_evidence_ids(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    retriever = LocalBM25Retriever(index, limit=4)
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence
    canonical_ids = {
        record["chunk_id"]
        for record in json.loads(paths.data_dir.joinpath("chunks_lipitor.json").read_text())[
            "chunks"
        ]
    }
    assert all(item.evidence_id in canonical_ids for item in evidence)


@pytest.mark.asyncio
async def test_adapter_honors_limit_and_routing(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    retriever = LocalBM25Retriever(index, limit=1)
    evidence = await retriever.retrieve("storage", (Product.LIPITOR,))
    assert len(evidence) == 1
    assert evidence[0].product is Product.LIPITOR


@pytest.mark.asyncio
async def test_adapter_request_path_does_no_file_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    retriever = LocalBM25Retriever(index, limit=4)

    def _forbid_reads(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("request path performed corpus file I/O")

    monkeypatch.setattr(Path, "read_text", _forbid_reads)
    monkeypatch.setattr(Path, "read_bytes", _forbid_reads)
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence


def test_loader_missing_manifest_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(tmp_path / "data", tmp_path / "docs")
    assert isinstance(info.value.__cause__, OSError)


def test_loader_invalid_json_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_dir.joinpath("manifest.json").write_text("{not json")
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(data_dir, tmp_path / "docs")
    assert isinstance(info.value.__cause__, json.JSONDecodeError)


def test_loader_schema_fault_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_dir.joinpath("manifest.json").write_text(json.dumps({"chunks": "not-a-list"}))
    with pytest.raises(CorpusUnavailable):
        load_local_corpus(data_dir, tmp_path / "docs")


def test_loader_stale_corpus_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    canonical = paths.data_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    with pytest.raises(CorpusUnavailable, match="stale"):
        load_local_corpus(paths.data_dir, paths.docs_dir)


def test_loader_legacy_rows_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(
        json.dumps([{"id": 0, "text": "legacy", "contextualized": "legacy"}])
    )
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(paths.data_dir, paths.docs_dir)
    assert info.value.__cause__ is not None
    assert "legacy" in str(info.value.__cause__)


def test_loader_error_message_never_contains_corpus_content(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    canonical = paths.data_dir.joinpath("chunks_lipitor.json")
    secret = "SECRET_MEDICAL_EVIDENCE_PAYLOAD"
    canonical.write_text(f'{{"{secret}": "broken json')
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(paths.data_dir, paths.docs_dir)
    assert secret not in str(info.value)
