"""Versioned ingestion and index provenance contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import Field

from healthcare_rag.domain.models import Product, StrictModel

SCHEMA_VERSION = "1"
PARSER_VERSION = "docling-2"
CHUNKER_VERSION = "hybrid-1"


class ChunkRecord(StrictModel):
    chunk_id: str = Field(min_length=24, max_length=24)
    schema_version: str
    product: Product
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str
    parser_fingerprint: str
    chunker_fingerprint: str
    embedding_model: str
    heading_path: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    text: str = Field(min_length=1)
    contextualized: str = Field(min_length=1)


class IndexFingerprint(StrictModel):
    schema_version: str
    parser_fingerprint: str
    chunker_fingerprint: str
    embedding_model: str
    chunk_target: int
    chunk_overlap: int
    digest: str


def content_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chunk_id(
    source_sha256: str,
    product: Product,
    heading_path: tuple[str, ...],
    text: str,
    embedding_model: str,
) -> str:
    material = "\0".join(
        (
            source_sha256,
            PARSER_VERSION,
            CHUNKER_VERSION,
            embedding_model,
            product.value,
            "/".join(heading_path),
            " ".join(text.split()),
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()[:24]


def make_index_fingerprint(
    embedding_model: str, chunk_target: int, chunk_overlap: int
) -> IndexFingerprint:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "parser_fingerprint": PARSER_VERSION,
        "chunker_fingerprint": CHUNKER_VERSION,
        "embedding_model": embedding_model,
        "chunk_target": chunk_target,
        "chunk_overlap": chunk_overlap,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return IndexFingerprint(
        schema_version=SCHEMA_VERSION,
        parser_fingerprint=PARSER_VERSION,
        chunker_fingerprint=CHUNKER_VERSION,
        embedding_model=embedding_model,
        chunk_target=chunk_target,
        chunk_overlap=chunk_overlap,
        digest=digest,
    )


def convert_legacy_chunks(
    rows: list[dict[str, Any]],
    source_path: Path,
    product: Product,
    embedding_model: str,
) -> tuple[ChunkRecord, ...]:
    source_hash = content_sha256(source_path)
    records: list[ChunkRecord] = []
    seen: set[str] = set()
    for row in rows:
        text = str(row.get("text", "")).strip()
        contextualized = str(row.get("contextualized", text)).strip()
        if not text or not contextualized:
            continue
        metadata = row.get("metadata")
        headings: tuple[str, ...] = ()
        if isinstance(metadata, dict) and isinstance(metadata.get("headings"), list):
            headings = tuple(str(item) for item in metadata["headings"])
        raw_pages = row.get("page_numbers", [])
        pages = tuple(int(page) for page in raw_pages) if isinstance(raw_pages, list) else ()
        chunk_id = make_chunk_id(source_hash, product, headings, text, embedding_model)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                schema_version=SCHEMA_VERSION,
                product=product,
                source_sha256=source_hash,
                source_revision=source_hash[:16],
                parser_fingerprint=PARSER_VERSION,
                chunker_fingerprint=CHUNKER_VERSION,
                embedding_model=embedding_model,
                heading_path=headings,
                page_numbers=pages,
                text=text,
                contextualized=contextualized,
            )
        )
    return tuple(records)
