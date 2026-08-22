"""Pure, deterministic BM25 ranking with stable evidence-ID tie-breaking."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.index import LocalCorpusIndex


def bm25_score(
    query_tokens: Sequence[str],
    document_tokens: Sequence[str],
    document_frequency: Mapping[str, int],
    total_documents: int,
    average_document_length: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """BM25 score for one document (formula matches the pre-006 runtime baseline).

    The length-normalization denominator is ``tf + k1 * ((1 - b) + b * ratio)``
    — at ``b = 0.75`` that is ``tf + 1.2 * (0.25 + 0.75 * length/avgdl)``,
    identical to the baseline runtime. The reversed weighting
    ``(b + (1 - b) * ratio)`` would inflate short documents and is a
    regression.
    """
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
