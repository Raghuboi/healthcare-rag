"""Pure dense ranking and config fingerprint tests."""

from types import MappingProxyType

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.dense import (
    DenseIndex,
    DenseIndexMetadata,
    RetrievalConfig,
    rank_dense,
)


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
        "a-evidence": Evidence(
            evidence_id="a-evidence",
            product=Product.LIPITOR,
            source_revision="rev",
            text="a",
            score=0,
        ),
        "b-evidence": Evidence(
            evidence_id="b-evidence",
            product=Product.LIPITOR,
            source_revision="rev",
            text="b",
            score=0,
        ),
    }
    return DenseIndex(
        evidence_ids=("a-evidence", "b-evidence"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
        evidence_by_id=MappingProxyType(evidence),
        metadata=metadata,
    )


def test_dense_ranking_and_ties_are_deterministic() -> None:
    ranked = rank_dense((1.0, 0.0), _index(), (Product.LIPITOR,), 2)
    assert [item.evidence_id for item in ranked] == ["a-evidence", "b-evidence"]
    tied = rank_dense((2**-0.5, 2**-0.5), _index(), (Product.LIPITOR,), 2)
    assert [item.evidence_id for item in tied] == ["a-evidence", "b-evidence"]


def test_dense_rejects_wrong_dimension_or_normalization() -> None:
    with pytest.raises(ValueError, match="dimension"):
        rank_dense((1.0,), _index(), (Product.LIPITOR,), 2)
    with pytest.raises(ValueError, match="normalized"):
        rank_dense((0.5, 0.0), _index(), (Product.LIPITOR,), 2)


def test_config_fingerprint_changes_for_material_option() -> None:
    config = _config()
    changed = config.model_copy(update={"rrf_k": 61})
    assert config.fingerprint != changed.fingerprint
    assert config.weights.model_dump() == {"bm25": 1.0, "dense": 1.0}
