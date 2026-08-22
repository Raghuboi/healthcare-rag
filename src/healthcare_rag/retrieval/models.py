"""Pure retrieval data structures (no I/O, no application imports)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from healthcare_rag.domain.products import Product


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
