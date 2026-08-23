"""Candidate value and model/index identity contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.candidates import (
    CandidateHit,
    EmbeddingModelIdentity,
    FusedCandidate,
    RerankedCandidate,
    RerankerModelIdentity,
    VectorIndexIdentity,
)

_REVISION = "a" * 40


def _hit(**overrides: object) -> CandidateHit:
    values: dict[str, object] = {
        "evidence_id": "evidence-0001",
        "source": "sparse",
        "source_rank": 1,
        "raw_score": 3.5,
        "normalized_score": 0.7,
    }
    values.update(overrides)
    return CandidateHit(**values)


def test_candidate_hit_accepts_valid_values() -> None:
    hit = _hit()
    assert hit.evidence_id == "evidence-0001"
    assert hit.source == "sparse"
    assert hit.source_rank == 1
    assert hit.raw_score == 3.5
    assert hit.normalized_score == 0.7


@pytest.mark.parametrize("rank", [0, -1])
def test_candidate_hit_rejects_non_positive_rank(rank: int) -> None:
    with pytest.raises(ValidationError):
        _hit(source_rank=rank)


@pytest.mark.parametrize("score", [math.inf, -math.inf, math.nan])
def test_candidate_hit_rejects_non_finite_raw_score(score: float) -> None:
    with pytest.raises(ValidationError):
        _hit(raw_score=score)


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_candidate_hit_rejects_out_of_range_normalized_score(score: float) -> None:
    with pytest.raises(ValidationError):
        _hit(normalized_score=score)


def test_candidate_hit_rejects_unknown_source_label() -> None:
    with pytest.raises(ValidationError):
        _hit(source="bm25")


def test_candidate_hit_is_frozen() -> None:
    hit = _hit()
    with pytest.raises(ValidationError):
        hit.evidence_id = "evidence-0002"  # type: ignore[misc]


def test_fused_candidate_accepts_valid_values() -> None:
    fused = FusedCandidate(
        evidence_id="evidence-0001",
        sources=("sparse", "dense"),
        fused_rank=1,
        fused_score=0.016,
    )
    assert fused.sources == ("sparse", "dense")
    assert fused.fused_rank == 1


def test_fused_candidate_rejects_empty_and_duplicate_sources() -> None:
    with pytest.raises(ValidationError):
        FusedCandidate(evidence_id="evidence-0001", sources=(), fused_rank=1, fused_score=0.01)
    with pytest.raises(ValidationError):
        FusedCandidate(
            evidence_id="evidence-0001",
            sources=("sparse", "sparse"),
            fused_rank=1,
            fused_score=0.01,
        )


def test_fused_candidate_rejects_non_positive_rank_and_non_finite_score() -> None:
    with pytest.raises(ValidationError):
        FusedCandidate(
            evidence_id="evidence-0001", sources=("sparse",), fused_rank=0, fused_score=0.01
        )
    for score in (math.inf, math.nan):
        with pytest.raises(ValidationError):
            FusedCandidate(
                evidence_id="evidence-0001",
                sources=("sparse",),
                fused_rank=1,
                fused_score=score,
            )


def test_reranked_candidate_accepts_valid_values() -> None:
    reranked = RerankedCandidate(
        evidence_id="evidence-0001",
        source_rank=1,
        rerank_score=2.0,
        normalized_score=0.88,
    )
    assert reranked.rerank_score == 2.0
    assert reranked.normalized_score == 0.88


def test_reranked_candidate_rejects_invalid_ranks_and_scores() -> None:
    with pytest.raises(ValidationError):
        RerankedCandidate(
            evidence_id="evidence-0001", source_rank=0, rerank_score=0.0, normalized_score=0.5
        )
    with pytest.raises(ValidationError):
        RerankedCandidate(
            evidence_id="evidence-0001",
            source_rank=1,
            rerank_score=math.nan,
            normalized_score=0.5,
        )
    with pytest.raises(ValidationError):
        RerankedCandidate(
            evidence_id="evidence-0001", source_rank=1, rerank_score=1.0, normalized_score=1.5
        )


def test_embedding_model_identity_validates_revision_and_dimension() -> None:
    identity = EmbeddingModelIdentity(
        model_id="all-MiniLM-L6-v2", model_revision=_REVISION, dimension=384
    )
    assert identity.normalize_embeddings is True
    assert identity.model_revision == _REVISION
    with pytest.raises(ValidationError):
        EmbeddingModelIdentity(model_id="model", model_revision="short", dimension=384)
    with pytest.raises(ValidationError):
        EmbeddingModelIdentity(model_id="model", model_revision=_REVISION, dimension=0)
    with pytest.raises(ValidationError):
        EmbeddingModelIdentity(
            model_id="model", model_revision=_REVISION, dimension=384, normalize_embeddings=False
        )


def test_reranker_model_identity_validates_revision() -> None:
    identity = RerankerModelIdentity(model_id="cross-encoder", model_revision=_REVISION)
    assert identity.model_id == "cross-encoder"
    with pytest.raises(ValidationError):
        RerankerModelIdentity(model_id="cross-encoder", model_revision="x" * 40)


def test_vector_index_identity_validates_name_vectorizer_and_fingerprint() -> None:
    identity = VectorIndexIdentity(
        index_name="monograph_chunks",
        vectorizer="none",
        index_fingerprint="b" * 64,
    )
    assert identity.index_name == "monograph_chunks"
    assert identity.vectorizer == "none"
    with pytest.raises(ValidationError):
        VectorIndexIdentity(index_name="Bad-Name", vectorizer="none")
    with pytest.raises(ValidationError):
        VectorIndexIdentity(index_name="monograph_chunks", vectorizer="")
    with pytest.raises(ValidationError):
        VectorIndexIdentity(
            index_name="monograph_chunks", vectorizer="none", index_fingerprint="short"
        )
