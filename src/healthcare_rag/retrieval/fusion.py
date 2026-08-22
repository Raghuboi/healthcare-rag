"""Single pure weighted reciprocal-rank fusion primitive.

``reciprocal_rank_fusion`` is the only RRF implementation in the repository:
rank-based only, evidence rankings in, fused evidence ranking out. Query
planning (``healthcare_rag.retrieval.query_planning``) and the planned BM25
adapter consume this primitive; no duplicate fusion code exists anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from healthcare_rag.domain.evidence import Evidence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Evidence]],
    *,
    rrf_k: int,
    weights: Sequence[float],
    candidate_depth: int,
) -> tuple[Evidence, ...]:
    """Fuse ranks only across independently ranked evidence lists.

    Rank-based only: raw BM25 scores are never compared across lists. Each
    list is truncated to ``candidate_depth`` positions and contributes
    ``weight / (rrf_k + position)`` per evidence item; an empty list is
    allowed and contributes nothing. Evidence is deduped by canonical ID
    (the first occurrence's authority text/provenance is preserved) and
    final ties break by evidence ID, so repeated runs are byte-for-byte
    stable. The fused RRF score is written back to ``Evidence.score`` as a
    diagnostic only; the per-list score is never compared.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if candidate_depth <= 0:
        raise ValueError("candidate_depth must be positive")
    if not rankings:
        raise ValueError("rankings must not be empty")
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights must have the same length")
    if any(
        isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0 for weight in weights
    ):
        raise ValueError("RRF weights must be positive finite numbers")

    scores: dict[str, float] = {}
    best: dict[str, Evidence] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[str] = set()
        for position, item in enumerate(ranking[:candidate_depth], start=1):
            if item.evidence_id in seen:
                raise ValueError("a ranking contains duplicate evidence")
            seen.add(item.evidence_id)
            scores[item.evidence_id] = scores.get(item.evidence_id, 0.0) + weight / (
                rrf_k + position
            )
            best.setdefault(item.evidence_id, item)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return tuple(
        best[evidence_id].model_copy(update={"score": score}) for evidence_id, score in ordered
    )
