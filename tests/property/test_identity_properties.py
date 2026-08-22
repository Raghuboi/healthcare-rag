"""Chunk identity and index-fingerprint invariants (Plan 011).

Property tests target real invariants only: chunk IDs are deterministic,
insensitive to whitespace runs, and collision-resistant to material changes
(content/source/product/heading-path single-change tests live beside the
fixed cases in ``tests/unit/ingestion/test_ingestion_identity.py``; the
randomized determinism test moved here from that file).  Index fingerprints
are deterministic and change with configuration.  Bounded examples, no
timing.
"""

from __future__ import annotations

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import make_chunk_id, make_index_fingerprint

_SOURCE_HASH = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)
_TEXT = st.text(min_size=1, max_size=200)
_HEADINGS = st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=3).map(tuple)
_WHITESPACE = " \t\n\r\u00a0\u2003\u3000"
_NON_WHITESPACE = st.characters(max_codepoint=0x2FFF).filter(lambda c: not c.isspace())


def _join_with(words: tuple[str, ...], separators: tuple[str, ...]) -> str:
    if not separators:
        return " ".join(words)
    parts: list[str] = []
    for index, word in enumerate(words):
        parts.append(word)
        if index < len(words) - 1:
            parts.append(separators[index % len(separators)])
    return "".join(parts)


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
    varied = _join_with(tuple(words), tuple(separators))
    assert make_chunk_id("a" * 64, Product.LIPITOR, (), single) == make_chunk_id(
        "a" * 64, Product.LIPITOR, (), varied
    )


@settings(max_examples=75, deadline=None)
@given(
    st.integers(min_value=1, max_value=4096),
    st.integers(min_value=1, max_value=4096),
    st.integers(min_value=0, max_value=512),
)
def test_index_fingerprint_changes_with_chunk_target(
    first_target: int, second_target: int, chunk_overlap: int
) -> None:
    assume(first_target != second_target)
    first = make_index_fingerprint(chunk_target=first_target, chunk_overlap=chunk_overlap)
    second = make_index_fingerprint(chunk_target=second_target, chunk_overlap=chunk_overlap)
    assert first.digest != second.digest
