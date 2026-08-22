"""Transparent reciprocal-rank fusion over independently ranked backends."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

FusionBackend = Literal["bm25", "dense", "rrf"]


@dataclass(frozen=True)
class RankedCandidate:
    """One backend-ranked evidence ID with raw and bounded diagnostic scores."""

    evidence_id: str
    source_rank: int
    raw_score: float
    normalized_score: float
    backend: FusionBackend

    def __post_init__(self) -> None:
        if self.source_rank < 1:
            raise ValueError("source_rank must be positive")
        if not math.isfinite(self.raw_score):
            raise ValueError("raw_score must be finite")
        if not 0 <= self.normalized_score <= 1:
            raise ValueError("normalized_score must be between 0 and 1")


def reciprocal_rank_fusion(
    rankings: Mapping[FusionBackend, Sequence[RankedCandidate]],
    *,
    rrf_k: int,
    weights: Mapping[FusionBackend, float],
    candidate_depth: int,
) -> tuple[RankedCandidate, ...]:
    """Fuse ranks only; incomparable BM25/cosine scores remain diagnostic.

    Missing backend lists, duplicate evidence within one backend, incorrect
    source ranks, and backend-label drift fail closed. Final ties use evidence
    ID, so repeated runs are byte-for-byte stable.
    """
    if rrf_k <= 0 or candidate_depth <= 0:
        raise ValueError("rrf_k and candidate_depth must be positive")
    if set(rankings) != set(weights) or not rankings:
        raise ValueError("rankings and weights must contain the same backends")
    if any(not ranking for ranking in rankings.values()):
        raise ValueError("every RRF backend must provide a non-empty ranking")
    if any(weight <= 0 for weight in weights.values()):
        raise ValueError("RRF weights must be positive")

    scores: dict[str, float] = {}
    for backend in sorted(rankings):
        seen: set[str] = set()
        for position, candidate in enumerate(rankings[backend][:candidate_depth], start=1):
            if candidate.backend != backend:
                raise ValueError("candidate backend label mismatch")
            if candidate.source_rank != position:
                raise ValueError("candidate source ranks must be contiguous and ordered")
            if candidate.evidence_id in seen:
                raise ValueError("backend ranking contains duplicate evidence")
            seen.add(candidate.evidence_id)
            scores[candidate.evidence_id] = scores.get(candidate.evidence_id, 0.0) + (
                weights[backend] / (rrf_k + position)
            )

    maximum = sum(weight / (rrf_k + 1) for weight in weights.values())
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return tuple(
        RankedCandidate(
            evidence_id=evidence_id,
            source_rank=rank,
            raw_score=score,
            normalized_score=min(1.0, score / maximum),
            backend="rrf",
        )
        for rank, (evidence_id, score) in enumerate(ordered, start=1)
    )
