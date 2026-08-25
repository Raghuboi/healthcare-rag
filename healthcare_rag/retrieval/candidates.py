"""Shared retrieval candidate/identity types."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator

from healthcare_rag.domain.strict import StrictModel

CandidateSource = Literal["sparse", "dense", "hybrid"]

EVIDENCE_ID_MIN = 8
EVIDENCE_ID_MAX = 128
REVISION_PATTERN = r"^[0-9a-f]{40,64}$"


class CandidateHit(StrictModel):
    """One evidence ID ranked by one retrieval source with validated scores."""

    evidence_id: str = Field(min_length=EVIDENCE_ID_MIN, max_length=EVIDENCE_ID_MAX)
    source: CandidateSource
    source_rank: int = Field(ge=1)
    raw_score: float
    normalized_score: float = Field(ge=0, le=1)

    @field_validator("raw_score")
    @classmethod
    def _finite_raw_score(cls, value: float) -> float:
        """Reject non-finite native scores before they reach any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("raw_score must be finite")
        return value


class FusedCandidate(StrictModel):
    """One evidence ID after weighted reciprocal-rank fusion."""

    evidence_id: str = Field(min_length=EVIDENCE_ID_MIN, max_length=EVIDENCE_ID_MAX)
    sources: tuple[CandidateSource, ...] = Field(min_length=1)
    fused_rank: int = Field(ge=1)
    fused_score: float = Field(ge=0)

    @field_validator("sources")
    @classmethod
    def _unique_sources(cls, value: tuple[CandidateSource, ...]) -> tuple[CandidateSource, ...]:
        """Reject a source list that names the same source twice."""
        if len(set(value)) != len(value):
            raise ValueError("sources must not repeat a source")
        return value

    @field_validator("fused_score")
    @classmethod
    def _finite_fused_score(cls, value: float) -> float:
        """Reject non-finite fused scores before they reach reranking."""
        if not math.isfinite(value):
            raise ValueError("fused_score must be finite")
        return value


class EmbeddingModelIdentity(StrictModel):
    """Pinned embedding model identity: id, immutable revision, dimension."""

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(pattern=REVISION_PATTERN)
    dimension: int = Field(gt=0)
    normalize_embeddings: Literal[True] = True


class RerankerModelIdentity(StrictModel):
    """Pinned reranking model identity: id plus immutable revision."""

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(pattern=REVISION_PATTERN)


class VectorIndexIdentity(StrictModel):
    """Pinned vector-index identity: collection name, vectorizer, fingerprint."""

    index_name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    vectorizer: str = Field(min_length=1)
    index_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
