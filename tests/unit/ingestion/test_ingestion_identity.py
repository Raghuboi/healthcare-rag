"""Identity algorithm tests: stable chunk IDs, hashes, tokenization, fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    make_chunk_id,
    source_sha256,
)


def test_chunk_id_changes_with_content() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information changed.")
    assert base != changed



def test_source_sha256_hashes_file_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source bytes")
    assert source_sha256(source) == hashlib.sha256(b"source bytes").hexdigest()



# ---------------------------------------------------------------------------
# Randomized invariants (bounded Hypothesis examples, no timing) folded from
# the former property cohort: chunk IDs are deterministic and insensitive to
# whitespace runs; index fingerprints change with the chunk target.
# ---------------------------------------------------------------------------
_SOURCE_HASH = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)
_TEXT = st.text(min_size=1, max_size=200)
_HEADINGS = st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=3).map(tuple)
_WHITESPACE = " \t\n\r\u00a0\u2003\u3000"
_NON_WHITESPACE = st.characters(max_codepoint=0x2FFF).filter(lambda c: not c.isspace())


@settings(max_examples=75, deadline=None)
@given(_SOURCE_HASH, _HEADINGS, _TEXT)
def test_chunk_id_is_deterministic(source_hash: str, headings: tuple[str, ...], text: str) -> None:
    first = make_chunk_id(source_hash, Product.LIPITOR, headings, text)
    second = make_chunk_id(source_hash, Product.LIPITOR, headings, text)
    assert first == second
    assert len(first) == 24


@settings(max_examples=75, deadline=None)
@given(
    st.lists(_NON_WHITESPACE, min_size=1, max_size=6),
    st.lists(st.text(alphabet=_WHITESPACE, min_size=1, max_size=3), min_size=0, max_size=6),
)
def test_chunk_id_is_insensitive_to_whitespace_runs(
    words: list[str], separators: list[str]
) -> None:
    single = " ".join(words)
    if not separators:
        varied = single
    else:
        parts: list[str] = []
        for index, word in enumerate(words):
            parts.append(word)
            if index < len(words) - 1:
                parts.append(separators[index % len(separators)])
        varied = "".join(parts)
    assert make_chunk_id("a" * 64, Product.LIPITOR, (), single) == make_chunk_id(
        "a" * 64, Product.LIPITOR, (), varied
    )
