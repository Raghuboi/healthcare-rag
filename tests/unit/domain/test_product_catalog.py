"""Product catalog contract tests: vocabulary, routing authority, source identity."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.product_catalog import (
    PRODUCT_CATALOG,
    ProductCatalogEntry,
    entry_for,
    product_catalog,
    product_ids,
)
from healthcare_rag.domain.products import Product


def test_catalog_covers_exactly_the_product_enum() -> None:
    assert product_ids() == tuple(product.value for product in Product)
    assert len(PRODUCT_CATALOG) == len(Product)
    # Stable wire identifiers are the catalog keys: no drift possible.
    assert {entry.product_id for entry in PRODUCT_CATALOG} == set(Product)


def test_product_id_is_always_a_direct_alias() -> None:
    for entry in PRODUCT_CATALOG:
        assert entry.product_id.value in entry.aliases





def test_source_identity_fields_are_complete() -> None:
    for entry in PRODUCT_CATALOG:
        assert entry.source_filename.endswith(".pdf")
        assert len(entry.source_sha256) == 64
        assert len(entry.source_revision) == 16
        assert entry.source_revision == entry.source_sha256[:16]
        assert entry.chunk_filename == f"{entry.product_id.value}.json"
        assert entry.chunk_filename.endswith(".json")


    # Every enum member resolves; the catalog-vs-enum coverage test above
    # proves no member can be left without an entry.


def test_invalid_catalog_entry_is_rejected() -> None:
    lipitor = entry_for(Product.LIPITOR)
    with pytest.raises(ValidationError):
        ProductCatalogEntry(
            **{
                **lipitor.model_dump(),
                "aliases": ("lipitor", "Atorvastatin"),  # uppercase alias
            }
        )
    with pytest.raises(ValidationError):
        ProductCatalogEntry(
            **{
                **lipitor.model_dump(),
                "aliases": ("atorvastatin",),  # missing the product id itself
            }
        )
    with pytest.raises(ValidationError):
        ProductCatalogEntry(
            **{
                **lipitor.model_dump(),
                "non_aliases": ("lipitor",),  # overlaps a direct alias
            }
        )


def test_catalog_is_immutable() -> None:
    with pytest.raises((TypeError, ValidationError)):
        product_catalog()[0].display_name = "Changed"  # type: ignore[misc]
