"""Shared pytest fixtures for the test suite.

One canonical ``evidence`` fixture shared by every test that exercises
validated answers (application service, error mapping, rendering). Keep
fixtures here instead of redefining them per test file; the per-file
copies were byte-identical duplication.
"""

from __future__ import annotations

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product


@pytest.fixture
def evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-12345678",
        product=Product.LIPITOR,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Storage",
        text="Store Lipitor between 15 and 30 degrees Celsius.",
        score=1.0,
    )
