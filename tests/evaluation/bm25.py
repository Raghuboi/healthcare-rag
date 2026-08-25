"""Eval-owned lexical control: immutable corpus index and deterministic BM25 ranking.

Single owner of the offline retrieval benchmark backends (``bm25``/``planned`` and
the ``original`` control); scoring and ranking are pinned by the accepted baseline.
Evaluation-only; never imported by the runtime.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from healthcare_rag.application.errors import CorpusUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.ingestion import (
    ChunkRecord,
    CorpusManifest,
    IndexFingerprint,
    ManifestError,
    load_manifest,
    tokenize,
    validate_corpus,
)
from healthcare_rag.retrieval.ranking import reciprocal_rank_fusion
from healthcare_rag.retrieval.rewriting import (
    ORIGINAL_WEIGHT,
    RRF_K,
    VARIANT_WEIGHT,
    DeterministicQueryPlanner,
    QueryPlanner,
)


@dataclass(frozen=True)
class TokenizedDocument:
    """One canonical chunk pre-tokenized for the lexical index."""

    chunk_id: str
    product: Product
    tokens: tuple[str, ...]
    text: str
    contextualized: str
    page_numbers: tuple[int, ...]
    source_revision: str
    token_count: int


@dataclass(frozen=True)
class ProductStats:
    """Per-product lexical statistics used by BM25 scoring."""

    product: Product
    documents: tuple[TokenizedDocument, ...]
    document_frequency: Mapping[str, int]
    total_documents: int
    average_document_length: float


@dataclass(frozen=True)
class LocalCorpusIndex:
    """Immutable tokenized corpus with per-product lexical statistics."""

    documents: tuple[TokenizedDocument, ...]
    product_stats: Mapping[Product, ProductStats]
    evidence_by_id: Mapping[str, Evidence]
    corpus_fingerprint: str
    index_fingerprint: str

    @classmethod
    def from_records(
        cls,
        records: Sequence[ChunkRecord],
        manifest: CorpusManifest,
    ) -> LocalCorpusIndex:
        """Build the index from validated canonical records and their manifest."""
        documents = tuple(
            TokenizedDocument(
                chunk_id=record.chunk_id,
                product=record.product,
                tokens=tokenize(record.contextualized),
                text=record.text,
                contextualized=record.contextualized,
                page_numbers=record.page_numbers,
                source_revision=record.source_revision,
                token_count=record.token_count,
            )
            for record in sorted(records, key=lambda item: (item.product.value, item.chunk_id))
        )
        by_product: dict[Product, list[TokenizedDocument]] = {}
        for document in documents:
            by_product.setdefault(document.product, []).append(document)
        product_stats: dict[Product, ProductStats] = {}
        for product, product_documents in by_product.items():
            expected = manifest.products[product.value].chunk_count
            if len(product_documents) != expected:
                raise ValueError(f"corpus chunk count mismatch for {product.value}")
            product_stats[product] = _build_stats(product, tuple(product_documents))
        evidence_by_id = {
            document.chunk_id: Evidence(
                evidence_id=document.chunk_id,
                product=document.product,
                source_revision=document.source_revision,
                page_numbers=document.page_numbers,
                text=document.text,
                score=0.0,
            )
            for document in documents
        }
        return cls(
            documents=documents,
            product_stats=MappingProxyType(product_stats),
            evidence_by_id=MappingProxyType(evidence_by_id),
            corpus_fingerprint=manifest.corpus_fingerprint,
            index_fingerprint=manifest.index_fingerprint.digest,
        )

    def evidence(self, chunk_id: str) -> Evidence | None:
        """Return the canonical evidence for a chunk ID, if present."""
        return self.evidence_by_id.get(chunk_id)


def _build_stats(product: Product, documents: tuple[TokenizedDocument, ...]) -> ProductStats:
    """Precompute immutable lexical document frequencies and average length."""
    document_frequency: dict[str, int] = {}
    for document in documents:
        for token in set(document.tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    total = len(documents)
    average = sum(len(document.tokens) for document in documents) / max(total, 1)
    return ProductStats(
        product=product,
        documents=documents,
        document_frequency=MappingProxyType(document_frequency),
        total_documents=total,
        average_document_length=average,
    )


def load_corpus_index(
    data_dir: Path,
    docs_dir: Path,
    *,
    expected_index_fingerprint: IndexFingerprint | None = None,
) -> tuple[tuple[ChunkRecord, ...], LocalCorpusIndex]:
    """Validate the canonical corpus against its manifest and build the index."""
    try:
        manifest = load_manifest(data_dir / "manifest.json")
        records = validate_corpus(
            manifest,
            data_dir,
            docs_dir,
            expected_index_fingerprint=expected_index_fingerprint,
        )
        return records, LocalCorpusIndex.from_records(records, manifest)
    except ManifestError as error:
        raise CorpusUnavailableError("local corpus is missing, stale, or invalid") from (
            error.__cause__ if error.__cause__ is not None else error
        )
    except OSError as error:
        raise CorpusUnavailableError("local corpus is missing, stale, or invalid") from error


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
