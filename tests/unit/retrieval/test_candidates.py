"""Candidate value and model/index identity contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.candidates import (
    CandidateHit,
    EmbeddingModelIdentity,
    FusedCandidate,
    RerankerModelIdentity,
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


@pytest.mark.parametrize("score", [math.inf, -math.inf, math.nan])
def test_candidate_hit_rejects_non_finite_raw_score(score: float) -> None:
    with pytest.raises(ValidationError):
        _hit(raw_score=score)


def test_candidate_hit_is_frozen() -> None:
    hit = _hit()
    with pytest.raises(ValidationError):
        hit.evidence_id = "evidence-0002"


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
