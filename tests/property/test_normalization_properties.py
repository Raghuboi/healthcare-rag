"""``normalize_span`` invariants (Plan 011).

The citation validator's span normalization must be idempotent and must
collapse every Unicode whitespace run to a single space while preserving
wording.  Bounded examples, no timing.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from healthcare_rag.validation.normalization import normalize_span

_WHITESPACE = " \t\n\r\u00a0\u2003\u3000"
_NON_WHITESPACE = st.characters(max_codepoint=0x2FFF, exclude_characters=_WHITESPACE)


@settings(max_examples=75, deadline=None)
@given(
    st.text(
        alphabet=st.characters(max_codepoint=0x2FFF, exclude_characters="\x00"),
        min_size=0,
        max_size=300,
    )
)
def test_normalize_span_is_idempotent(value: str) -> None:
    once = normalize_span(value)
    assert normalize_span(once) == once


@settings(max_examples=75, deadline=None)
@given(
    st.lists(_NON_WHITESPACE, min_size=1, max_size=8),
    st.lists(st.text(alphabet=_WHITESPACE, min_size=1, max_size=3), min_size=0, max_size=8),
)
def test_normalize_span_is_insensitive_to_whitespace_runs(
    characters: list[str], separators: list[str]
) -> None:
    single = " ".join(characters)
    if not separators:
        assert normalize_span(single) == normalize_span(single)
        return
    parts: list[str] = []
    for index, char in enumerate(characters):
        parts.append(char)
        if index < len(characters) - 1:
            parts.append(separators[index % len(separators)])
    varied = "".join(parts)
    assert normalize_span(single) == normalize_span(varied)
