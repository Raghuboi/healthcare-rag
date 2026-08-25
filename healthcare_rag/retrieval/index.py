"""Immutable lexical corpus index, built exactly once at startup."""

from __future__ import annotations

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
    ManifestError,
    load_manifest,
    tokenize,
    validate_corpus,
)
from healthcare_rag.retrieval.models import ProductStats, TokenizedDocument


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


def load_local_corpus(data_dir: Path, docs_dir: Path) -> LocalCorpusIndex:
    """Build the immutable corpus index once at startup."""
    try:
        manifest = load_manifest(data_dir / "manifest.json")
        records = validate_corpus(manifest, data_dir, docs_dir)
        return LocalCorpusIndex.from_records(records, manifest)
    except ManifestError as error:
        raise CorpusUnavailableError("local corpus is missing, stale, or invalid") from (
            error.__cause__ if error.__cause__ is not None else error
        )
    except OSError as error:
        raise CorpusUnavailableError("local corpus is missing, stale, or invalid") from error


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
