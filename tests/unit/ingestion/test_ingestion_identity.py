"""Identity algorithm tests: stable chunk IDs, hashes, tokenization, fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    content_sha256,
    count_tokens,
    make_chunk_id,
    make_index_fingerprint,
    source_sha256,
    tokenize,
)


def test_chunk_id_changes_with_content() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information changed.")
    assert base != changed


def test_chunk_id_changes_with_source() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("b" * 64, Product.LIPITOR, (), "Storage information.")
    assert base != changed


def test_chunk_id_changes_with_heading_path() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("a" * 64, Product.LIPITOR, ("Storage",), "Storage information.")
    assert base != changed


def test_chunk_id_normalizes_whitespace() -> None:
    assert make_chunk_id("a" * 64, Product.LIPITOR, (), "a  b") == make_chunk_id(
        "a" * 64, Product.LIPITOR, (), "a b"
    )


def test_chunk_id_does_not_depend_on_embedding_availability() -> None:
    # Lexical chunk identity is embedding-free: identical source/content must
    # yield the same ID regardless of whether an embedding was ever produced.
    assert make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.") == make_chunk_id(
        "a" * 64, Product.LIPITOR, (), "Storage information."
    )


def test_content_sha256_hashes_utf8_text() -> None:
    text = "Storage information."
    assert content_sha256(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert len(content_sha256(text)) == 64


def test_source_sha256_hashes_file_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source bytes")
    assert source_sha256(source) == hashlib.sha256(b"source bytes").hexdigest()


def test_tokenize_matches_lexical_tokenizer() -> None:
    assert tokenize("Adverse Reactions (ADRs) 25\u00b0C") == (
        "adverse",
        "reactions",
        "adrs",
        "25",
        "c",
    )
    assert tokenize("Storage information.") == ("storage", "information")
    assert tokenize("") == ()


def test_count_tokens_matches_tokenize_length() -> None:
    assert count_tokens("Storage information.") == len(tokenize("Storage information.")) == 2


def test_index_fingerprint_changes_with_configuration() -> None:
    first = make_index_fingerprint(chunk_target=512, chunk_overlap=64)
    second = make_index_fingerprint(chunk_target=768, chunk_overlap=64)
    assert first.digest != second.digest


def test_index_fingerprint_reflects_embedding_availability() -> None:
    none_model = make_index_fingerprint(chunk_target=512, chunk_overlap=64, embedding_model=None)
    some_model = make_index_fingerprint(
        chunk_target=512, chunk_overlap=64, embedding_model="example/embedding"
    )
    assert none_model.digest != some_model.digest
    assert none_model.embedding_model is None


def test_index_fingerprint_is_deterministic() -> None:
    first = make_index_fingerprint(chunk_target=512, chunk_overlap=64)
    second = make_index_fingerprint(chunk_target=512, chunk_overlap=64)
    assert first.digest == second.digest
    assert len(first.digest) == 64
