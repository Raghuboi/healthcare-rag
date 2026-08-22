"""Prebuilt local dense-index contract tests (no model download)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever, load_local_corpus
from healthcare_rag.adapters.retrieval.local_dense import (
    DenseUnavailable,
    LocalDenseRetriever,
    LocalHybridRetriever,
    load_dense_index,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.dense import (
    DenseIndexMetadata,
    RetrievalConfig,
    evidence_ids_fingerprint,
)
from tests.support.corpus import build_synthetic_corpus


class FixedEmbedder:
    def encode_one(self, text: str) -> tuple[float, ...]:
        del text
        return (1.0, 0.0)


def _config() -> RetrievalConfig:
    return RetrievalConfig.model_validate(
        {
            "schema_version": 1,
            "id": "fixture",
            "model_id": "fixture/model",
            "model_revision": "a" * 40,
            "tokenizer_id": "fixture/tokenizer",
            "normalize_embeddings": True,
            "dimension": 2,
            "library": "sentence-transformers",
            "library_version": "6.0.0",
            "batch_size": 2,
            "candidate_depth": 4,
            "rrf_k": 60,
            "weights": {"bm25": 1.0, "dense": 1.0},
            "latency_budget_ms": 250.0,
        }
    )


def _write_index(directory: Path, corpus, config: RetrievalConfig) -> None:
    np = pytest.importorskip("numpy", reason="optional retrieval-dense group is not installed")
    directory.mkdir()
    evidence_ids = tuple(sorted(corpus.evidence_by_id))
    matrix = np.asarray(
        [(1.0, 0.0) if index == 0 else (0.0, 1.0) for index in range(len(evidence_ids))],
        dtype=np.float32,
    )
    matrix_path = directory / "embeddings.npy"
    np.save(matrix_path, matrix, allow_pickle=False)
    (directory / "evidence-ids.json").write_text(json.dumps(evidence_ids))
    ids_fingerprint = evidence_ids_fingerprint(evidence_ids)
    metadata = DenseIndexMetadata(
        config_fingerprint=config.fingerprint,
        corpus_fingerprint=corpus.corpus_fingerprint,
        index_fingerprint=hashlib.sha256(b"fixture-index").hexdigest(),
        model_id=config.model_id,
        model_revision=config.model_revision,
        tokenizer_id=config.tokenizer_id,
        normalize_embeddings=True,
        dimension=2,
        library="sentence-transformers",
        library_version="6.0.0",
        document_count=len(evidence_ids),
        evidence_ids_fingerprint=ids_fingerprint,
        matrix_sha256=hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
    )
    (directory / "metadata.json").write_text(
        json.dumps(metadata.model_dump(mode="json"), sort_keys=True)
    )


@pytest.mark.asyncio
async def test_prebuilt_index_loads_and_returns_stable_ranks(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    corpus = load_local_corpus(paths.data_dir, paths.docs_dir)
    config = _config()
    directory = tmp_path / "dense"
    _write_index(directory, corpus, config)
    index = load_dense_index(corpus, config, directory)
    retriever = LocalDenseRetriever(index, FixedEmbedder(), limit=3)
    first = await retriever.retrieve("query", (Product.LIPITOR, Product.METFORMIN))
    second = await retriever.retrieve("query", (Product.LIPITOR, Product.METFORMIN))
    assert [item.evidence_id for item in first] == [item.evidence_id for item in second]
    assert first[0].score == 1.0
    assert all(0 <= item.score <= 1 for item in first)


@pytest.mark.asyncio
async def test_hybrid_calls_independent_backends_and_returns_stable_rrf(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    corpus = load_local_corpus(paths.data_dir, paths.docs_dir)
    config = _config()
    directory = tmp_path / "dense"
    _write_index(directory, corpus, config)
    index = load_dense_index(corpus, config, directory)
    dense = LocalDenseRetriever(index, FixedEmbedder(), limit=4)
    hybrid = LocalHybridRetriever(
        LocalBM25Retriever(corpus, limit=4),
        dense,
        index,
        config,
        limit=4,
    )
    first = await hybrid.retrieve("storage information", (Product.LIPITOR,))
    second = await hybrid.retrieve("storage information", (Product.LIPITOR,))
    assert [item.evidence_id for item in first] == [item.evidence_id for item in second]
    assert first
    assert all(0 <= item.score <= 1 for item in first)


def test_index_fingerprint_and_matrix_mismatches_fail_closed(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    corpus = load_local_corpus(paths.data_dir, paths.docs_dir)
    config = _config()
    directory = tmp_path / "dense"
    _write_index(directory, corpus, config)
    changed = config.model_copy(update={"rrf_k": 61})
    with pytest.raises(DenseUnavailable, match="config fingerprint"):
        load_dense_index(corpus, changed, directory)
    with (directory / "embeddings.npy").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(DenseUnavailable, match="checksum"):
        load_dense_index(corpus, config, directory)


def test_missing_index_has_actionable_error(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    corpus = load_local_corpus(paths.data_dir, paths.docs_dir)
    with pytest.raises(DenseUnavailable, match="not prepared"):
        load_dense_index(corpus, _config(), tmp_path / "missing")
