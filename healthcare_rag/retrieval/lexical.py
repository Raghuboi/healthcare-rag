"""Pure, deterministic BM25 ranking with stable evidence-ID tie-breaking."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.ingestion import tokenize
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.ranking import reciprocal_rank_fusion
from healthcare_rag.retrieval.rewriting import (
    ORIGINAL_WEIGHT,
    RRF_K,
    VARIANT_WEIGHT,
    DeterministicQueryPlanner,
    QueryPlanner,
)


def bm25_score(
    query_tokens: Sequence[str],
    document_tokens: Sequence[str],
    document_frequency: Mapping[str, int],
    total_documents: int,
    average_document_length: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """BM25 score for one document (formula matches the pre-006 runtime baseline)."""
    frequencies = Counter(document_tokens)
    length = max(len(document_tokens), 1)
    score = 0.0
    for token, query_frequency in Counter(query_tokens).items():
        term_frequency = frequencies[token]
        if not term_frequency:
            continue
        document_count = document_frequency.get(token, 0)
        inverse_document_frequency = math.log(
            1 + (total_documents - document_count + 0.5) / (document_count + 0.5)
        )
        normalized = (term_frequency * (k1 + 1)) / (
            term_frequency + k1 * ((1 - b) + b * length / max(average_document_length, 1.0))
        )
        score += inverse_document_frequency * normalized * query_frequency
    return score


def rank(
    query_tokens: Sequence[str],
    index: LocalCorpusIndex,
    products: Sequence[Product],
    limit: int,
) -> tuple[Evidence, ...]:
    """Rank evidence for the requested products; ties break by evidence ID."""
    if not query_tokens or limit <= 0:
        return ()
    candidates: list[Evidence] = []
    for product in products:
        stats = index.product_stats[product]
        for document in stats.documents:
            score = bm25_score(
                query_tokens,
                document.tokens,
                stats.document_frequency,
                stats.total_documents,
                stats.average_document_length,
            )
            if score <= 0:
                continue
            evidence = index.evidence(document.chunk_id)
            if evidence is None:
                continue
            candidates.append(evidence.model_copy(update={"score": score}))
    candidates.sort(key=lambda item: (-item.score, item.evidence_id))
    return tuple(candidates[:limit])


class LocalBM25Retriever:
    """Eval-control lexical retriever over a prebuilt immutable index."""

    def __init__(self, index: LocalCorpusIndex, limit: int = 4) -> None:
        self._index = index
        self._limit = limit

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank the immutable startup index without corpus file I/O or mutation."""
        return rank(tokenize(query), self._index, products, self._limit)


class PlannedBM25Retriever:
    """Eval-control planned BM25 retriever over a prebuilt immutable index."""

    def __init__(
        self,
        index: LocalCorpusIndex,
        *,
        limit: int = 4,
        candidate_depth: int = 20,
        mode: str = "full",
        variant_weight: float = VARIANT_WEIGHT,
        rrf_k: int = RRF_K,
        planner: QueryPlanner | None = None,
    ) -> None:
        if mode not in ("none", "section", "full"):
            raise ValueError("query planning mode must be 'none', 'section', or 'full'")
        if candidate_depth <= 0 or rrf_k <= 0:
            raise ValueError("candidate depth and rrf_k must be positive")
        if (
            isinstance(variant_weight, bool)
            or not math.isfinite(variant_weight)
            or variant_weight <= 0
        ):
            raise ValueError("query planning variant weight must be a positive finite number")
        self._index = index
        self._limit = limit
        self._candidate_depth = candidate_depth
        self._mode = mode
        self._variant_weight = variant_weight
        self._rrf_k = rrf_k
        self._planner = planner if planner is not None else DeterministicQueryPlanner()

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank the immutable startup index; planning happens after policy."""
        original = tokenize(query)
        if not original:
            return ()
        if self._mode == "none":
            return rank(original, self._index, products, self._limit)
        plan = self._planner.plan(query)
        if not plan.original:
            return ()
        rankings = [rank(plan.original, self._index, products, self._candidate_depth)]
        for variant in plan.variants:
            if self._mode == "section" and variant.kind != "section":
                continue
            rankings.append(rank(variant.tokens, self._index, products, self._candidate_depth))
        if len(rankings) == 1:
            return rankings[0][: self._limit]
        weights = [ORIGINAL_WEIGHT] + [self._variant_weight] * (len(rankings) - 1)
        fused = reciprocal_rank_fusion(
            rankings,
            rrf_k=self._rrf_k,
            weights=weights,
            candidate_depth=self._candidate_depth,
        )
        return fused[: self._limit]
