"""Frozen retrieval candidate values shared by every retrieval stage.

``CandidateHit``, ``FusedCandidate``, and ``RerankedCandidate`` are the
candidate identity contracts of the semantic retrieval pipeline: one evidence
ID ranked by one source, its weighted-RRF fusion, and its bounded reranking
result. Every value is a strict, frozen Pydantic model so candidates from
untrusted backends (Weaviate scores, reranker logits) fail closed at the
trust boundary before they reach fusion or reranking arithmetic — non-finite
scores, out-of-range normalized scores, and non-positive ranks are rejected
at construction.

``CandidateSource`` labels the retrieval source that produced a candidate.
Labels are source vocabularies, not providers: ``sparse`` covers any lexical
backend (including the current BM25 runtime), ``dense`` any vector backend,
and ``hybrid`` the combined Weaviate hybrid output. Reranking never changes a
candidate's source — it preserves identity and only reorders or rescales — so
no ``reranker`` label exists.

The model/index identity types (``EmbeddingModelIdentity``,
``RerankerModelIdentity``, ``VectorIndexIdentity``) pin the immutable
revision of every model and index a profile may reference; they are values
here so both ``retrieval/profiles.py`` and the future adapters share one
identity contract. Revisions are immutable commit-style digests
(40-64 lowercase hex), so a model or index build is reproducible by identity.
"""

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
    """One evidence ID ranked by one retrieval source with validated scores.

    ``source_rank`` is the 1-based position the source assigned (contiguous
    ranks are enforced by the source's own ranking primitive, not here).
    ``raw_score`` is the source's native diagnostic score and must be finite;
    ``normalized_score`` is the bounded ``[0, 1]`` diagnostic projection used
    by downstream arithmetic. Both scores are diagnostics only: rank-based
    fusion never compares raw scores across sources.
    """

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
    """One evidence ID after weighted reciprocal-rank fusion.

    ``sources`` names every source ranking that contributed to the fused
    score (at least one, no duplicates); ``fused_rank`` is the 1-based
    position in the fused list; ``fused_score`` is the non-negative weighted
    RRF total ``sum(weight / (rrf_k + position))`` and must be finite.
    """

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


class RerankedCandidate(StrictModel):
    """One bounded-input candidate and its finite reranker scores.

    ``source_rank`` is the candidate's 1-based position in the bounded input
    the reranker received; ``rerank_score`` is the reranker's native logit
    and must be finite; ``normalized_score`` is the sigmoid-bounded ``[0, 1]``
    diagnostic projection. Identity (``evidence_id``) and rank are validated
    against the bounded input by ``apply_rerank_scores`` in
    ``healthcare_rag.retrieval.reranking``, never trusted on their own.
    """

    evidence_id: str = Field(min_length=EVIDENCE_ID_MIN, max_length=EVIDENCE_ID_MAX)
    source_rank: int = Field(ge=1)
    rerank_score: float
    normalized_score: float = Field(ge=0, le=1)

    @field_validator("rerank_score")
    @classmethod
    def _finite_rerank_score(cls, value: float) -> float:
        """Reject non-finite reranker logits before they reach any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("rerank_score must be finite")
        return value


class EmbeddingModelIdentity(StrictModel):
    """Pinned embedding model identity: id, immutable revision, dimension.

    The revision is an immutable commit-style digest, so a profile that
    references this identity is reproducible; the embedding dimension is
    checked against every produced vector by the embedding client adapter.
    Normalized embeddings are required (``normalize_embeddings`` is pinned to
    ``True``): cosine similarity semantics are part of the identity contract.
    """

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(pattern=REVISION_PATTERN)
    dimension: int = Field(gt=0)
    normalize_embeddings: Literal[True] = True


class RerankerModelIdentity(StrictModel):
    """Pinned reranking model identity: id plus immutable revision.

    The revision is an immutable commit-style digest, so a profile that
    references this identity is reproducible.
    """

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(pattern=REVISION_PATTERN)


class VectorIndexIdentity(StrictModel):
    """Pinned vector-index identity: collection name, vectorizer, fingerprint.

    ``index_name`` follows the backend collection-naming vocabulary
    (lowercase alphanumeric plus underscore, starting with a letter) and
    ``vectorizer`` names the embedding strategy the collection was built with
    (for example ``"none"`` for externally supplied vectors). ``index_fingerprint``
    optionally pins the built corpus so a re-indexed collection is visible in
    the profile fingerprint without re-deriving it.
    """

    index_name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    vectorizer: str = Field(min_length=1)
    index_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
