"""Identity algorithm tests: stable chunk IDs, hashes, tokenization, fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    make_chunk_id,
    make_index_fingerprint,
    source_sha256,
)


def test_chunk_id_changes_with_content() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information changed.")
    assert base != changed


def test_chunk_id_normalizes_whitespace() -> None:
    assert make_chunk_id("a" * 64, Product.LIPITOR, (), "a  b") == make_chunk_id(
        "a" * 64, Product.LIPITOR, (), "a b"
    )


def test_source_sha256_hashes_file_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source bytes")
    assert source_sha256(source) == hashlib.sha256(b"source bytes").hexdigest()


def test_index_fingerprint_changes_with_configuration() -> None:
    first = make_index_fingerprint(chunk_target=512, chunk_overlap=64)
    second = make_index_fingerprint(chunk_target=768, chunk_overlap=64)
    assert first.digest != second.digest
