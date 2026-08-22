"""Immutable BM25 retriever adapters over the startup-built corpus index.

Two retriever adapters share the same immutable index:

- :class:`LocalBM25Retriever` — the original single-query lexical retriever.
- :class:`PlannedBM25Retriever` — bounded deterministic query planning on top
  of the same BM25 ranking: the untouched original query is always ranked,
  then up to three reviewed lexical variants, fused with weighted RRF
  (original weight 1.0, variant weight configurable). ``mode="none"`` is the
  kill switch and behaves byte-for-byte like the original retriever.

Planning happens inside ``retrieve`` — after the application service has
already run safety/product routing on the untouched original — so blocked,
refused, and urgent requests call neither the planner nor the retriever.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.ingestion.manifest import (
    ManifestError,
    load_manifest,
    validate_corpus,
)
from healthcare_rag.retrieval.fusion import reciprocal_rank_fusion
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.lexical import rank
from healthcare_rag.retrieval.query_planning import (
    ORIGINAL_WEIGHT,
    RRF_K,
    VARIANT_WEIGHT,
    QueryPlan,
    QueryPlanner,
    build_query_plan,
)

QueryPlanningMode = Literal["none", "section", "full"]


class LocalBM25Retriever:
    """Retrieve over a prebuilt immutable index; performs zero corpus file I/O.

    The index is built once at startup (see :func:`load_local_corpus`) and
    injected; each request only tokenizes the query and scores in memory.
    """

    def __init__(self, index: LocalCorpusIndex, limit: int = 4) -> None:
        self._index = index
        self._limit = limit

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank the immutable startup index without corpus file I/O or mutation."""
        return rank(tokenize(query), self._index, products, self._limit)


class DeterministicQueryPlanner:
    """Application QueryPlanner over the reviewed bounded lexical tables.

    The optional ``route`` callable is injected by the composition root (or
    eval harness) and supplies the product-routing verdict used by the
    product-change rejection guard; the adapter itself never imports safety.
    """

    def __init__(self, route: Callable[[str], object] | None = None) -> None:
        self._route = route

    def plan(self, query: str) -> QueryPlan:
        """Build the strict plan; the original query is always mandatory."""
        return build_query_plan(query, route=self._route)


class PlannedBM25Retriever:
    """Retrieve over a prebuilt immutable index with bounded query planning.

    The original query is always ranked (V0, weight 1.0); up to three
    reviewed deterministic variants are ranked independently with the same
    canonical BM25 and fused with weighted reciprocal-rank fusion. Candidate
    lists are deduped by canonical evidence ID with stable ID tie-breaking,
    and the final truncation limit is the same ``limit`` the original
    retriever uses. ``mode="none"`` skips planning entirely (original only).
    """

    def __init__(
        self,
        index: LocalCorpusIndex,
        *,
        limit: int = 4,
        candidate_depth: int = 20,
        mode: QueryPlanningMode = "full",
        variant_weight: float = VARIANT_WEIGHT,
        rrf_k: int = RRF_K,
        planner: QueryPlanner | None = None,
    ) -> None:
        if mode not in ("none", "section", "full"):
            raise ValueError("query planning mode must be 'none', 'section', or 'full'")
        if candidate_depth <= 0:
            raise ValueError("query planning candidate depth must be positive")
        if rrf_k <= 0:
            raise ValueError("query planning rrf_k must be positive")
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


def load_local_corpus(data_dir: Path, docs_dir: Path) -> LocalCorpusIndex:
    """Build the immutable corpus index once at startup.

    Missing, stale, malformed, or legacy-format corpus data raises the typed
    operational :class:`CorpusUnavailable` with the original cause preserved.
    """
    try:
        manifest = load_manifest(data_dir / "manifest.json")
        records = validate_corpus(manifest, data_dir, docs_dir)
        return LocalCorpusIndex.from_records(records, manifest)
    except ManifestError as error:
        raise CorpusUnavailable("local corpus is missing, stale, or invalid") from (
            error.__cause__ if error.__cause__ is not None else error
        )
    except OSError as error:
        raise CorpusUnavailable("local corpus is missing, stale, or invalid") from error
