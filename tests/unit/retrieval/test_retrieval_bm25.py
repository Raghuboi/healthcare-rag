"""BM25 formula and tie-breaking tests against hand-computed expectations."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.lexical import bm25_score, rank
from healthcare_rag.retrieval.models import ProductStats, TokenizedDocument
from tests.support.corpus import build_synthetic_corpus


def _document(chunk_id: str, tokens: tuple[str, ...]) -> TokenizedDocument:
    return TokenizedDocument(
        chunk_id=chunk_id,
        product=Product.LIPITOR,
        tokens=tokens,
        text=" ".join(tokens),
        contextualized=" ".join(tokens),
        page_numbers=(1,),
        source_revision="r" * 16,
        token_count=len(tokens),
    )


def _stats(documents: tuple[TokenizedDocument, ...]) -> ProductStats:
    frequencies: dict[str, int] = {}
    for document in documents:
        for token in set(document.tokens):
            frequencies[token] = frequencies.get(token, 0) + 1
    total = len(documents)
    average = sum(len(d.tokens) for d in documents) / max(total, 1)
    return ProductStats(
        product=Product.LIPITOR,
        documents=documents,
        document_frequency=frequencies,
        total_documents=total,
        average_document_length=average,
    )


def test_bm25_single_document_single_term_formula() -> None:
    documents = (_document("a" * 24, ("storage",)),)
    stats = _stats(documents)
    score = bm25_score(
        ("storage",),
        documents[0].tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    assert score == pytest.approx(math.log(4 / 3))


def test_bm25_term_in_every_document_lowers_idf() -> None:
    documents = (
        _document("a" * 24, ("storage", "information")),
        _document("b" * 24, ("storage", "monograph")),
    )
    stats = _stats(documents)
    score = bm25_score(
        ("storage",),
        documents[0].tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    assert score == pytest.approx(math.log(1.2))


def _baseline_bm25_score(
    query_tokens: tuple[str, ...], document_tokens: tuple[str, ...], stats: ProductStats
) -> float:
    """Inline pre-006 baseline BM25 score for rank-order comparison."""
    frequencies = Counter(document_tokens)
    length = max(len(document_tokens), 1)
    score = 0.0
    for token, query_frequency in Counter(query_tokens).items():
        term_frequency = frequencies[token]
        if not term_frequency:
            continue
        document_count = stats.document_frequency[token]
        inverse_document_frequency = math.log(
            1 + (stats.total_documents - document_count + 0.5) / (document_count + 0.5)
        )
        normalized = (
            term_frequency
            * (1.2 + 1)
            / (
                term_frequency
                + 1.2 * (0.25 + 0.75 * length / max(stats.average_document_length, 1.0))
            )
        )
        score += inverse_document_frequency * normalized * query_frequency
    return score


def test_rank_order_matches_pre_006_baseline() -> None:
    documents = (
        _document("a" * 24, ("storage", "storage", "x", "y")),
        _document("b" * 24, ("storage",)),
    )
    stats = _stats(documents)
    index = _minimal_index(documents)
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=10)
    baseline_order = sorted(
        documents,
        key=lambda doc: (-_baseline_bm25_score(("storage",), doc.tokens, stats), doc.chunk_id),
    )
    assert [item.evidence_id for item in ranked] == [doc.chunk_id for doc in baseline_order]
    assert ranked[0].evidence_id == "b" * 24


def _minimal_index(documents: tuple[TokenizedDocument, ...]) -> LocalCorpusIndex:
    stats = _stats(documents)
    evidence_by_id = {
        doc.chunk_id: Evidence(
            evidence_id=doc.chunk_id,
            product=doc.product,
            source_revision=doc.source_revision,
            page_numbers=doc.page_numbers,
            text=doc.text,
            score=0.0,
        )
        for doc in documents
    }
    return LocalCorpusIndex(
        documents=documents,
        product_stats={Product.LIPITOR: stats},
        evidence_by_id=evidence_by_id,
        corpus_fingerprint="c" * 64,
        index_fingerprint="i" * 64,
    )


def test_rank_ties_broken_by_evidence_id() -> None:
    first = _document("b" * 24, ("storage",))
    second = _document("a" * 24, ("storage",))
    index = _minimal_index((first, second))
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=10)
    assert [item.evidence_id for item in ranked] == ["a" * 24, "b" * 24]


def test_rank_bounded_by_product_routing(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    index = LocalCorpusIndex.from_records(records, manifest)
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=4)
    assert ranked
    assert all(item.product is Product.LIPITOR for item in ranked)
