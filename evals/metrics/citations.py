"""Pure deterministic citation and evidence-coverage metrics (Plan 012).

All flags are produced by execution from *validated displayed content* only;
metrics never see raw quotes, evidence text, or queries. ``None`` means the
metric is undefined for the input (no claims, no gold, no cited evidence)
and is excluded from report aggregates.
"""

from __future__ import annotations

from collections.abc import Sequence


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def exact_span(quote: str, text: str) -> bool:
    """True when the quote is an exact normalized span of the evidence text."""
    return _normalized(quote) in _normalized(text)


def citation_validity(valid_flags: Sequence[bool]) -> float | None:
    """Fraction of claims whose citations are all valid; None with no claims."""
    if not valid_flags:
        return None
    return sum(valid_flags) / len(valid_flags)


def citation_completeness(claim_citation_counts: Sequence[int]) -> float | None:
    """Fraction of claims with at least one citation; None with no claims."""
    if not claim_citation_counts:
        return None
    return sum(1 for count in claim_citation_counts if count >= 1) / len(claim_citation_counts)


def unsupported_claim_count(valid_flags: Sequence[bool]) -> int:
    """Number of claims that failed citation validation (zero for a blocking pass)."""
    return sum(1 for flag in valid_flags if not flag)


def evidence_coverage(coverage_flags: Sequence[bool]) -> float | None:
    """Fraction of gold expectations satisfied by cited evidence; None with no gold."""
    if not coverage_flags:
        return None
    return sum(coverage_flags) / len(coverage_flags)


def page_completeness(page_flags: Sequence[bool]) -> float | None:
    """Fraction of gold page expectations met by cited evidence; None with no gold."""
    if not page_flags:
        return None
    return sum(page_flags) / len(page_flags)


def heading_completeness(heading_flags: Sequence[bool]) -> float | None:
    """Fraction of gold heading expectations met by cited evidence; None with no gold."""
    if not heading_flags:
        return None
    return sum(heading_flags) / len(heading_flags)


def span_completeness(span_flags: Sequence[bool]) -> float | None:
    """Fraction of gold span expectations present in cited evidence; None with no gold."""
    if not span_flags:
        return None
    return sum(span_flags) / len(span_flags)


def revision_consistency(consistent_flags: Sequence[bool]) -> float | None:
    """Fraction of cited evidence from the active corpus revision; None if none cited."""
    if not consistent_flags:
        return None
    return sum(consistent_flags) / len(consistent_flags)
