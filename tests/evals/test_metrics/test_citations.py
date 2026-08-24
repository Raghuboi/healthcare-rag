"""Citation validity/completeness/coverage metric tests."""

from __future__ import annotations

import pytest

from evals.metrics.citations import (
    citation_validity,
)


def test_citation_validity() -> None:
    assert citation_validity([True, True, True]) == pytest.approx(1.0)
    assert citation_validity([True, False, True]) == pytest.approx(2 / 3)
    assert citation_validity([]) is None
