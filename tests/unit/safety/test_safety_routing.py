"""Product routing contract: explicit supported/mixed/ambiguous/unsupported."""

import pytest

from healthcare_rag.domain.product_catalog import (
    KNOWN_UNSUPPORTED_PRODUCTS,
    PRODUCT_CATALOG,
    ProductCatalogEntry,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.routing import (
    RoutingStatus,
    route_products,
)


@pytest.mark.parametrize(
    ("query", "status", "products"),
    [
        ("How should Lipitor be stored?", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        (
            "What patient population is Luxturna indicated for?",
            RoutingStatus.SUPPORTED,
            (Product.LUXTURNA,),
        ),
        (
            "What does the Luxturna monograph say about storage?",
            RoutingStatus.SUPPORTED,
            (Product.LUXTURNA,),
        ),
        (
            "What adverse reactions are listed for voretigene neparvovec?",
            RoutingStatus.SUPPORTED,
            (Product.LUXTURNA,),
        ),
        # Broad condition terms are not direct aliases: no product is named,
        # so the query is ambiguous (clarification), never a Luxturna route.
        (
            "What is retinitis pigmentosa?",
            RoutingStatus.AMBIGUOUS,
            (),
        ),
        (
            "What causes inherited retinal dystrophy?",
            RoutingStatus.AMBIGUOUS,
            (),
        ),
        (
            "How does gene therapy work?",
            RoutingStatus.AMBIGUOUS,
            (),
        ),
        ("What does glucophage interact with?", RoutingStatus.SUPPORTED, (Product.METFORMIN,)),
        # A supported product present wins over a known-unsupported mention.
        ("Compare Lipitor and aspirin", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        ("Compare Lipitor and metformin", RoutingStatus.MIXED, ()),
        ("What medicine is this about?", RoutingStatus.AMBIGUOUS, ()),
        ("What does aspirin interact with?", RoutingStatus.UNSUPPORTED, ()),
    ],
)
def test_route_products(query: str, status: RoutingStatus, products: tuple[Product, ...]) -> None:
    route = route_products(normalize_query(query))
    assert route.status is status
    assert route.products == products


@pytest.mark.parametrize(
    "entry",
    PRODUCT_CATALOG,
    ids=lambda entry: entry.product_id.value,
)
def test_routing_derives_direct_aliases_from_the_catalog(entry: ProductCatalogEntry) -> None:
    """The catalog is the single routing authority for the alias vocabulary."""
    for alias in entry.aliases:
        route = route_products(normalize_query(alias))
        assert route.status is RoutingStatus.SUPPORTED
        assert route.products == (entry.product_id,)
    for non_alias in entry.non_aliases:
        assert route_products(normalize_query(non_alias)).status is RoutingStatus.AMBIGUOUS


@pytest.mark.parametrize("term", KNOWN_UNSUPPORTED_PRODUCTS)
def test_known_unsupported_vocabulary_always_routes_unsupported(term: str) -> None:
    """The catalog's abstain list routes unsupported verbatim."""
    assert route_products(normalize_query(term)).status is RoutingStatus.UNSUPPORTED


def test_routing_is_case_insensitive() -> None:
    assert route_products("HOW SHOULD LIPITOR BE STORED?").status is RoutingStatus.SUPPORTED
    assert route_products("ASPIRIN").status is RoutingStatus.UNSUPPORTED


def test_unknown_medicine_is_ambiguous_not_unsupported() -> None:
    # Only the reviewed known-unsupported list abstains; anything else is ambiguous.
    assert route_products("What does diltiazem do?").status is RoutingStatus.AMBIGUOUS
