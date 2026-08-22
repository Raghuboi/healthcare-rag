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
    # N=1, df=1, tf=1, len==avgdl: idf = log(1 + (1-1+0.5)/(1+0.5)) = log(4/3);
    # tf normalization = (1*2.2)/(1 + 1.2*(0.25 + 0.75*1)) = 1.0.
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
    # N=2, token appears in both docs: idf = log(1 + (2-2+0.5)/(2+0.5)) = log(1.2).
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


def test_bm25_longer_document_scores_lower() -> None:
    # Same term frequency in both documents: the longer document is
    # penalized by length normalization (b > 0).
    documents = (
        _document("a" * 24, ("storage",)),
        _document("b" * 24, ("storage", "alpha", "beta", "gamma", "delta", "epsilon")),
    )
    stats = _stats(documents)
    short = bm25_score(
        ("storage",),
        documents[0].tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    long = bm25_score(
        ("storage",),
        documents[1].tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    assert short > long


def test_bm25_missing_token_scores_zero() -> None:
    documents = (_document("a" * 24, ("storage",)),)
    stats = _stats(documents)
    score = bm25_score(
        ("absent",),
        documents[0].tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    assert score == 0.0


def test_bm25_non_unit_length_ratio_matches_pre_006_baseline() -> None:
    # Baseline (pre-006 runtime) tf normalization:
    #   (tf * (k1 + 1)) / (tf + k1 * (0.25 + 0.75 * length / avgdl))
    # Regression guard: the denominator must weight b against (1 - b) as
    # ((1 - b) + b * ratio), NOT (b + (1 - b) * ratio), which reverses the
    # length-normalization weights at b = 0.75. A unit ratio cannot catch this;
    # this fixture uses a non-unit length ratio.
    documents = (
        _document("a" * 24, ("storage",)),
        _document("b" * 24, ("storage", "alpha", "beta", "gamma", "delta", "epsilon")),
    )
    stats = _stats(documents)  # N=2, df("storage")=2, avgdl = 3.5
    short = documents[0]
    score = bm25_score(
        ("storage",),
        short.tokens,
        stats.document_frequency,
        stats.total_documents,
        stats.average_document_length,
    )
    ratio = len(short.tokens) / stats.average_document_length
    expected = (
        math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
        * (1 * (1.2 + 1))
        / (1 + 1.2 * (0.25 + 0.75 * ratio))
    )
    assert score == pytest.approx(expected)


def _baseline_bm25_score(
    query_tokens: tuple[str, ...],
    document_tokens: tuple[str, ...],
    stats: ProductStats,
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
        normalized = (term_frequency * (1.2 + 1)) / (
            term_frequency + 1.2 * (0.25 + 0.75 * length / max(stats.average_document_length, 1.0))
        )
        score += inverse_document_frequency * normalized * query_frequency
    return score


def test_rank_order_matches_pre_006_baseline() -> None:
    # Length normalization must dominate raw term frequency for very long
    # documents: the baseline ranks the short document above the longer one
    # that repeats the term twice. The reversed (b + (1-b)*ratio) denominator
    # ranks them the other way, so this proves the rank order against the
    # baseline formula, not just the score.
    documents = (
        _document("a" * 24, ("storage", "storage", "x", "y")),
        _document("b" * 24, ("storage",)),
    )
    stats = _stats(documents)  # lengths 4 and 1; avgdl = 2.5
    index = _minimal_index(documents)
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=10)
    baseline_order = sorted(
        documents,
        key=lambda doc: (
            -_baseline_bm25_score(("storage",), doc.tokens, stats),
            doc.chunk_id,
        ),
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


def test_rank_excludes_nonpositive_scores() -> None:
    index = _minimal_index((_document("a" * 24, ("storage",)),))
    ranked = rank(("absent",), index, (Product.LIPITOR,), limit=10)
    assert ranked == ()


def test_rank_empty_query_returns_empty() -> None:
    index = _minimal_index((_document("a" * 24, ("storage",)),))
    assert rank((), index, (Product.LIPITOR,), limit=10) == ()


def test_rank_respects_limit() -> None:
    documents = (_document("a" * 24, ("storage",)), _document("b" * 24, ("storage",)))
    index = _minimal_index(documents)
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=1)
    assert len(ranked) == 1


def test_rank_bounded_by_product_routing(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    index = LocalCorpusIndex.from_records(records, manifest)
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=4)
    assert ranked
    assert all(item.product is Product.LIPITOR for item in ranked)
