"""Product catalog contract tests: vocabulary, parity with routing, source identity."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.product_catalog import (
    PRODUCT_CATALOG,
    product_catalog,
    product_ids,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.safety.routing import PRODUCT_ALIASES


def test_catalog_covers_exactly_the_product_enum() -> None:
    assert product_ids() == tuple(product.value for product in Product)
    assert len(PRODUCT_CATALOG) == len(Product)
    assert {entry.product_id for entry in PRODUCT_CATALOG} == set(Product)


def test_catalog_aliases_match_reviewed_routing_boundary() -> None:
    for entry in PRODUCT_CATALOG:
        assert entry.aliases == PRODUCT_ALIASES[entry.product_id]


def test_weaviate_filter_values_match_product_ids() -> None:
    for entry in PRODUCT_CATALOG:
        assert entry.weaviate_filter_value == entry.product_id.value


def test_catalog_is_immutable() -> None:
    with pytest.raises((TypeError, ValidationError)):
        product_catalog()[0].display_name = "Changed"
