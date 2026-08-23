"""Pure bounded reranking contracts: identity preservation and stage protocols.

A reranker receives a bounded tuple of existing candidates plus one finite
score per bounded candidate and must return every input ID exactly once — no
invented IDs, no dropped IDs, finite scores, deterministic evidence-ID tie
breaks, and the unranked tail preserved in order. :func:`apply_rerank_scores`
enforces all of that in pure Python, so an SDK adapter can never corrupt
candidate identity.

``RerankScore`` carries one bounded-input candidate and its finite raw
reranker score; ``apply_rerank_scores`` applies the scores to a bounded
prefix of the candidates and writes the sigmoid-bounded ``[0, 1]`` diagnostic
score back to ``Evidence.score``.

``CandidateReranker`` is the internal reranking-stage protocol below the
application ports: it consumes fused candidates and returns one score per
bounded candidate, which the stage validates through
:func:`apply_rerank_scores`. ``RerankClient`` is the raw provider-client
boundary (one finite score per input text, in order); the stage pairs those
scores with candidate identities — the client's pairing is never trusted.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import (
    EVIDENCE_ID_MAX,
    EVIDENCE_ID_MIN,
    FusedCandidate,
)


class RerankScore(StrictModel):
    """One bounded-input candidate and its finite raw reranker score.

    ``source_rank`` is the candidate's 1-based position in the bounded input
    the reranker received; ``raw_score`` is the reranker's native logit and
    must be finite. Identity (``evidence_id``) and rank are validated against
    the bounded input by :func:`apply_rerank_scores`, never trusted on their
    own.
    """

    evidence_id: str = Field(min_length=EVIDENCE_ID_MIN, max_length=EVIDENCE_ID_MAX)
    source_rank: int = Field(ge=1)
    raw_score: float

    @field_validator("raw_score")
    @classmethod
    def _finite_raw_score(cls, value: float) -> float:
        """Reject non-finite reranker logits before they reach any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("raw_score must be finite")
        return value


def _sigmoid(value: float) -> float:
    """Map a finite logit to a bounded diagnostic score without overflow."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def apply_rerank_scores(
    candidates: tuple[Evidence, ...],
    scores: tuple[RerankScore, ...],
    *,
    rerank_depth: int,
) -> tuple[Evidence, ...]:
    """Apply scores to a bounded prefix while preserving every candidate ID.

    Only the first ``rerank_depth`` candidates are reranked; the tail keeps
    its input order. The score set must contain exactly the bounded prefix's
    evidence IDs — duplicates, invented IDs, dropped IDs, and source-rank
    drift fail closed — and ties break by evidence ID, so repeated runs are
    byte-for-byte stable. The reranked prefix is returned with
    ``Evidence.score`` set to the sigmoid-bounded diagnostic of its raw
    score; a final identity check guarantees the output set equals the input
    set.
    """
    if rerank_depth <= 0:
        raise ValueError("rerank_depth must be positive")
    if not candidates:
        if scores:
            raise ValueError("reranker invented candidates for an empty input")
        return ()
    candidate_ids = [item.evidence_id for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate list contains duplicate evidence IDs")
    bounded = candidates[:rerank_depth]
    expected_ids = {item.evidence_id for item in bounded}
    score_ids = [item.evidence_id for item in scores]
    if len(score_ids) != len(set(score_ids)):
        raise ValueError("reranker returned duplicate evidence IDs")
    if set(score_ids) != expected_ids or len(scores) != len(bounded):
        raise ValueError("reranker introduced or dropped candidate IDs")
    if sorted(item.source_rank for item in scores) != list(range(1, len(bounded) + 1)):
        raise ValueError("reranker source ranks do not match the bounded input")
    by_id = {item.evidence_id: item for item in bounded}
    ordered = sorted(scores, key=lambda item: (-item.raw_score, item.evidence_id))
    reranked = tuple(
        by_id[item.evidence_id].model_copy(update={"score": _sigmoid(item.raw_score)})
        for item in ordered
    )
    output = reranked + candidates[len(bounded) :]
    if {item.evidence_id for item in output} != set(candidate_ids) or len(output) != len(
        candidates
    ):
        raise ValueError("reranking failed candidate identity preservation")
    return output


@runtime_checkable
class CandidateReranker(Protocol):
    """Internal learned-reranking stage boundary (below the application ports).

    The stage receives the fused candidates of one retrieval and returns one
    finite score per bounded candidate; identity preservation is enforced by
    :func:`apply_rerank_scores`, never by the provider. The stage resolves
    candidate evidence text through the startup index, and reranking runs
    only after safety/product routing has approved the untouched original.
    Provider faults map to the application error taxonomy by the adapter.
    """

    async def rerank(
        self, query: str, candidates: tuple[FusedCandidate, ...]
    ) -> tuple[RerankScore, ...]:
        """Score every bounded candidate; identity-preserving and finite."""
        ...


@runtime_checkable
class RerankClient(Protocol):
    """Internal raw reranking-client boundary (below the application ports).

    Adapters implement this protocol against a pinned
    :class:`healthcare_rag.retrieval.candidates.RerankerModelIdentity`; the
    core never imports a reranking SDK. The client returns exactly one finite
    raw score per input text, in input order; the stage pairs scores with
    candidate identities and validates identity preservation, never trusting
    the client's pairing.
    """

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order."""
        ...
