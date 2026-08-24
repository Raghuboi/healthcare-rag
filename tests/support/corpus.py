"""Shared synthetic canonical-corpus builder for hermetic tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    content_sha256,
    count_tokens,
    make_chunk_id,
    make_index_fingerprint,
)
from healthcare_rag.ingestion.manifest import json_bytes, write_corpus_manifest
from healthcare_rag.ingestion.models import (
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusSource,
)

SYNTHETIC_ROWS = (
    ("Storage information for the synthetic monograph.", (3,)),
    ("Adverse reactions are listed in the warning section.", (5,)),
)


@dataclass(frozen=True)
class CorpusPaths:
    """Paths in a freshly written synthetic canonical corpus."""

    data_dir: Path
    docs_dir: Path
    chunks_dir: Path
    manifest_path: Path


def build_synthetic_corpus(tmp_path: Path) -> CorpusPaths:
    """Write a complete three-product canonical corpus without legacy migration code."""
    data_dir = tmp_path / "data"
    chunks_dir = data_dir / "chunks"
    docs_dir = data_dir / "monographs"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    index_fingerprint = make_index_fingerprint(chunk_target=512, chunk_overlap=64)

    for product in Product:
        source = docs_dir / f"{product.value}.pdf"
        source.write_bytes(b"synthetic-source-pdf-bytes")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        records = tuple(
            ChunkRecord(
                chunk_id=make_chunk_id(source_hash, product, (), text),
                product=product,
                source_sha256=source_hash,
                source_revision=source_hash[:16],
                content_sha256=content_sha256(text),
                parser_fingerprint=PARSER_VERSION,
                chunker_fingerprint=CHUNKER_VERSION,
                heading_path=(),
                page_numbers=pages,
                text=text,
                contextualized=text,
                token_count=count_tokens(text),
            )
            for text, pages in SYNTHETIC_ROWS
        )
        envelope = CanonicalCorpusFile(
            product=product,
            source=CorpusSource(
                filename=source.name,
                sha256=source_hash,
                revision=source_hash[:16],
            ),
            parser_fingerprint=PARSER_VERSION,
            chunker_fingerprint=CHUNKER_VERSION,
            index_fingerprint=index_fingerprint,
            chunks=records,
        )
        (chunks_dir / f"{product.value}.json").write_bytes(json_bytes(envelope))

    manifest_path = data_dir / "manifest.json"
    write_corpus_manifest(data_dir, manifest_path, index_fingerprint)
    return CorpusPaths(data_dir, docs_dir, chunks_dir, manifest_path)
