"""Immutable LocalCorpusIndex tests: construction, stats, evidence lookup, fingerprints."""

from __future__ import annotations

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


def test_index_evidence_text_is_raw_authority_not_contextualized(tmp_path: Path) -> None:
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
    ranked = rank(("added",), index, (Product.LIPITOR,), limit=10)
    assert len(ranked) == 2
    for item in ranked:
        assert "added" not in item.text
        assert item.text


def test_index_rejects_count_mismatch(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    tampered_products = {
        key: entry.model_copy(update={"chunk_count": 99}) if key == "lipitor" else entry
        for key, entry in manifest.products.items()
    }
    tampered = manifest.model_copy(update={"products": tampered_products})
    with pytest.raises(ValueError, match="chunk count"):
        LocalCorpusIndex.from_records(records, tampered)


def test_index_documents_are_deterministically_ordered(tmp_path: Path) -> None:
    index = _index(tmp_path)
    ordered = [(doc.product.value, doc.chunk_id) for doc in index.documents]
    assert ordered == sorted(ordered)
