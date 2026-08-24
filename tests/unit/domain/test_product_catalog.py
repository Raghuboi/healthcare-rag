"""Product catalog contract tests: vocabulary, routing authority, source identity."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.product_catalog import (
    KNOWN_UNSUPPORTED_PRODUCTS,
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


def test_vocabulary_is_lowercase_disjoint_and_nonempty() -> None:
    for entry in PRODUCT_CATALOG:
        all_terms = (*entry.aliases, *entry.non_aliases)
        assert all(term == term.lower() for term in all_terms)
        assert all(term for term in all_terms)
        assert len(set(all_terms)) == len(all_terms)


def test_known_unsupported_vocabulary_is_lowercase_disjoint_and_alias_free() -> None:
    # The abstain list is part of the reviewed boundary: lowercase, unique,
    # and never overlapping the supported alias vocabulary (a supported
    # product always wins in routing, so overlap would be contradictory
    # data).  ``safety.routing`` compiles its matcher from this tuple.
    assert all(term == term.lower() and term for term in KNOWN_UNSUPPORTED_PRODUCTS)
    assert len(set(KNOWN_UNSUPPORTED_PRODUCTS)) == len(KNOWN_UNSUPPORTED_PRODUCTS)
    alias_terms = {alias for entry in PRODUCT_CATALOG for alias in entry.aliases}
    assert set(KNOWN_UNSUPPORTED_PRODUCTS).isdisjoint(alias_terms)


def test_weaviate_filter_values_match_product_ids() -> None:
    # The index filter contract: today every product filters by its stable
    # product id; a future product with a different filter value is an
    # explicit, reviewed catalog decision.
    for entry in PRODUCT_CATALOG:
        assert entry.weaviate_filter_value == entry.product_id.value


def test_source_identity_fields_are_complete() -> None:
    for entry in PRODUCT_CATALOG:
        assert entry.source_filename.endswith(".pdf")
        assert len(entry.source_sha256) == 64
        assert len(entry.source_revision) == 16
        assert entry.source_revision == entry.source_sha256[:16]
        assert entry.chunk_filename == f"{entry.product_id.value}.json"
        assert entry.chunk_filename.endswith(".json")


def test_entry_for_returns_the_matching_entry() -> None:
    assert entry_for(Product.LIPITOR).display_name == "Lipitor"
    assert entry_for(Product.METFORMIN).generic_name == "metformin"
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
