"""Ingestion identity and provenance tests."""

from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from healthcare_rag.domain.models import Product
from healthcare_rag.ingestion.schema import (
    convert_legacy_chunks,
    make_chunk_id,
    make_index_fingerprint,
)


@given(st.text(min_size=1), st.lists(st.text(), max_size=4).map(tuple))
def test_chunk_id_is_deterministic(text: str, headings: tuple[str, ...]) -> None:
    first = make_chunk_id("a" * 64, Product.LIPITOR, headings, text, "embedding-model")
    second = make_chunk_id("a" * 64, Product.LIPITOR, headings, text, "embedding-model")
    assert first == second
    assert len(first) == 24


def test_conversion_deduplicates_and_uses_source_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source bytes")
    row = {"text": "A factual chunk.", "contextualized": "A factual chunk.", "page_numbers": [2]}
    records = convert_legacy_chunks(
        [row, row], source, Product.METFORMIN, "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert len(records) == 1
    assert records[0].page_numbers == (2,)
    assert len(records[0].source_sha256) == 64


def test_index_fingerprint_changes_with_configuration() -> None:
    first = make_index_fingerprint("model-a", 512, 64)
    second = make_index_fingerprint("model-a", 768, 64)
    assert first.digest != second.digest
