"""Citation validity/completeness/coverage metric tests (Plan 012)."""

from __future__ import annotations

import pytest

from evals.metrics.citations import (
    citation_completeness,
    citation_validity,
    evidence_coverage,
    heading_completeness,
    page_completeness,
    revision_consistency,
    span_completeness,
    unsupported_claim_count,
)

# Flags below are produced by execution from validated displayed content only.


def test_citation_validity() -> None:
    assert citation_validity([True, True, True]) == pytest.approx(1.0)
    assert citation_validity([True, False, True]) == pytest.approx(2 / 3)
    assert citation_validity([]) is None


def test_citation_completeness() -> None:
    # each claim's citation count; complete means >= 1
    assert citation_completeness([1, 2, 1]) == pytest.approx(1.0)
    assert citation_completeness([1, 0, 2]) == pytest.approx(2 / 3)
    assert citation_completeness([]) is None


def test_unsupported_claim_count() -> None:
    assert unsupported_claim_count([True, False, True]) == 1
    assert unsupported_claim_count([True, True]) == 0


def test_evidence_coverage() -> None:
    gold_flags = [True, True, False]
    assert evidence_coverage(gold_flags) == pytest.approx(2 / 3)
    assert evidence_coverage([]) is None


def test_page_heading_span_completeness() -> None:
    assert page_completeness([True, False]) == pytest.approx(0.5)
    assert heading_completeness([True]) == pytest.approx(1.0)
    assert span_completeness([False, False]) == pytest.approx(0.0)
    assert page_completeness([]) is None
    assert heading_completeness([]) is None
    assert span_completeness([]) is None


def test_revision_consistency() -> None:
    assert revision_consistency([True, True]) == pytest.approx(1.0)
    assert revision_consistency([True, False]) == pytest.approx(0.5)
    assert revision_consistency([]) is None
