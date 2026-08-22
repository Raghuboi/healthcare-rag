"""Immutable LocalCorpusIndex tests: construction, stats, evidence lookup, fingerprints."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.lexical import rank
from tests.support.corpus import build_synthetic_corpus


def _index(tmp_path: Path) -> LocalCorpusIndex:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    return LocalCorpusIndex.from_records(records, manifest)


def test_index_builds_from_canonical_records(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    index = LocalCorpusIndex.from_records(records, manifest)
    assert len(index.documents) == 4
    assert index.corpus_fingerprint == manifest.corpus_fingerprint


def test_index_is_immutable(tmp_path: Path) -> None:
    index = _index(tmp_path)
    with pytest.raises(FrozenInstanceError):
        index.__setattr__("documents", ())


def test_index_evidence_lookup(tmp_path: Path) -> None:
    index = _index(tmp_path)
    first = index.documents[0]
    evidence = index.evidence(first.chunk_id)
    assert evidence is not None
    assert evidence.evidence_id == first.chunk_id
    assert evidence.product is first.product
    assert evidence.text == first.text
    assert index.evidence("0" * 24) is None


def test_index_evidence_text_is_raw_authority_not_contextualized(tmp_path: Path) -> None:
    # Ranking tokens come from `contextualized`, but Evidence.text must quote
    # the raw authority text so exact-span validation/rendering can never
    # quote contextual additions (Plan 006 authority boundary).
    rows = [
        {
            "text": "Storage information",
            "contextualized": "Storage information with added context.",
            "page_numbers": [3],
        },
        {
            "text": "Dosage instructions",
            "contextualized": "Dosage instructions with added context.",
            "page_numbers": [4],
        },
    ]
    paths = build_synthetic_corpus(tmp_path, rows=rows)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    index = LocalCorpusIndex.from_records(records, manifest)
    for document in index.documents:
        evidence = index.evidence(document.chunk_id)
        assert evidence is not None
        assert evidence.text == document.text
        assert evidence.text != document.contextualized
        assert document.text in document.contextualized
    # The query token exists only in the contextualized retrieval text; it must
    # still rank the document (ranking uses contextualized) while the surfaced
    # evidence quotes only the raw authority text.
    ranked = rank(("added",), index, (Product.LIPITOR,), limit=10)
    assert len(ranked) == 2
    for item in ranked:
        assert "added" not in item.text
        assert item.text


def test_index_product_stats_hand_verified(tmp_path: Path) -> None:
    index = _index(tmp_path)
    stats = index.product_stats[Product.LIPITOR]
    assert stats.total_documents == 2
    # Documents: "storage information for the synthetic monograph" (6 tokens)
    # and "adverse reactions are listed in the warning section" (8 tokens).
    assert stats.document_frequency["storage"] == 1
    assert stats.document_frequency["information"] == 1
    assert stats.average_document_length == pytest.approx(7.0)
    lipitor_documents = tuple(
        sorted(
            (doc for doc in index.documents if doc.product is Product.LIPITOR),
            key=lambda doc: doc.chunk_id,
        )
    )
    assert stats.documents == lipitor_documents


def test_index_fingerprints_come_from_manifest(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    index = LocalCorpusIndex.from_records(records, manifest)
    assert index.corpus_fingerprint == manifest.corpus_fingerprint
    assert index.index_fingerprint == manifest.index_fingerprint.digest


def test_index_rejects_count_mismatch(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    tampered_products = {
        key: (entry.model_copy(update={"chunk_count": 99}) if key == "lipitor" else entry)
        for key, entry in manifest.products.items()
    }
    tampered = manifest.model_copy(update={"products": tampered_products})
    with pytest.raises(ValueError, match="chunk count"):
        LocalCorpusIndex.from_records(records, tampered)


def test_index_documents_are_deterministically_ordered(tmp_path: Path) -> None:
    index = _index(tmp_path)
    ordered = [(doc.product.value, doc.chunk_id) for doc in index.documents]
    assert ordered == sorted(ordered)
