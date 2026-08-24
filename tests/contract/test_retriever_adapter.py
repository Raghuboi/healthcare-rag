"""Local BM25 adapter tests: canonical evidence, no request-time file I/O, typed faults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever, load_local_corpus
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
        for record in json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())[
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


def test_loader_stale_corpus_maps_to_corpus_unavailable(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    with pytest.raises(CorpusUnavailable, match="stale"):
        load_local_corpus(paths.data_dir, paths.docs_dir)
