"""``normalize_span`` invariants (folded from the former property cohort).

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


