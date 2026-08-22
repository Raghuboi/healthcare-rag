"""Model-free dense and hybrid adapter behavior tests."""

from types import MappingProxyType

import pytest

import healthcare_rag.adapters.retrieval.local_dense as dense_module
from healthcare_rag.adapters.retrieval.local_dense import (
    DenseUnavailable,
    LocalDenseRetriever,
    LocalHybridRetriever,
    SentenceTransformerEmbedder,
)
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.dense import DenseIndex, DenseIndexMetadata, RetrievalConfig


class FixedEmbedder:
    def encode_one(self, text: str) -> tuple[float, ...]:
        del text
        return (1.0, 0.0)


class FixedLexical:
    def __init__(self, evidence: tuple[Evidence, ...]) -> None:
        self._evidence = evidence

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        return self._evidence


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
            "candidate_depth": 2,
            "rrf_k": 60,
            "weights": {"bm25": 1.0, "dense": 1.0},
            "latency_budget_ms": 250.0,
        }
    )


def _index() -> DenseIndex:
    metadata = DenseIndexMetadata(
        config_fingerprint="a" * 64,
        corpus_fingerprint="b" * 64,
        index_fingerprint="c" * 64,
        model_id="fixture/model",
        model_revision="d" * 40,
        tokenizer_id="fixture/tokenizer",
        normalize_embeddings=True,
        dimension=2,
        library="sentence-transformers",
        library_version="6.0.0",
        document_count=2,
        evidence_ids_fingerprint="e" * 64,
        matrix_sha256="f" * 64,
    )
    evidence = {
        evidence_id: Evidence(
            evidence_id=evidence_id,
            product=Product.LIPITOR,
            source_revision="rev",
            text=f"authority-{evidence_id}",
            score=0,
        )
        for evidence_id in ("a-evidence", "b-evidence")
    }
    return DenseIndex(
        evidence_ids=("a-evidence", "b-evidence"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
        evidence_by_id=MappingProxyType(evidence),
        metadata=metadata,
    )


@pytest.mark.asyncio
async def test_dense_and_hybrid_are_independently_callable() -> None:
    index = _index()
    dense = LocalDenseRetriever(index, FixedEmbedder(), limit=2)
    dense_evidence = await dense.retrieve("query", (Product.LIPITOR,))
    assert [item.evidence_id for item in dense_evidence] == ["a-evidence", "b-evidence"]
    lexical = FixedLexical(
        (
            index.evidence_by_id["b-evidence"].model_copy(update={"score": 2.0}),
            index.evidence_by_id["a-evidence"].model_copy(update={"score": 1.0}),
        )
    )
    hybrid = LocalHybridRetriever(lexical, dense, index, _config(), limit=2)
    fused = await hybrid.retrieve("query", (Product.LIPITOR,))
    assert [item.evidence_id for item in fused] == ["a-evidence", "b-evidence"]
    assert all(0 <= item.score <= 1 for item in fused)


def test_sentence_transformer_missing_dependency_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str):
        raise ImportError(name)

    monkeypatch.setattr(dense_module, "import_module", missing)
    with pytest.raises(DenseUnavailable, match="retrieval-dense"):
        SentenceTransformerEmbedder(_config())
