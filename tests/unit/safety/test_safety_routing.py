"""Product routing contract: explicit supported/mixed/ambiguous/unsupported."""

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.routing import (
    PRODUCT_ALIASES,
    ProductRoute,
    RoutingStatus,
    route_products,
)


def test_alias_tables_cover_both_supported_products() -> None:
    assert set(PRODUCT_ALIASES) == {Product.LIPITOR, Product.METFORMIN}
    assert "lipitor" in PRODUCT_ALIASES[Product.LIPITOR]
    assert "atorvastatin" in PRODUCT_ALIASES[Product.LIPITOR]
    assert "metformin" in PRODUCT_ALIASES[Product.METFORMIN]
    assert "glucophage" in PRODUCT_ALIASES[Product.METFORMIN]


@pytest.mark.parametrize(
    ("query", "status", "products"),
    [
        ("How should Lipitor be stored?", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        (
            "What adverse reactions are listed for atorvastatin?",
            RoutingStatus.SUPPORTED,
            (Product.LIPITOR,),
        ),
        (
            "What dosage forms are listed for metformin?",
            RoutingStatus.SUPPORTED,
            (Product.METFORMIN,),
        ),
        ("What does glucophage interact with?", RoutingStatus.SUPPORTED, (Product.METFORMIN,)),
        # A supported product present wins over a known-unsupported mention.
        ("Compare Lipitor and aspirin", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        (
            "Does the Lipitor monograph discuss warfarin interactions?",
            RoutingStatus.SUPPORTED,
            (Product.LIPITOR,),
        ),
        ("Compare Lipitor and metformin", RoutingStatus.MIXED, ()),
        ("What medicine is this about?", RoutingStatus.AMBIGUOUS, ()),
        ("What does aspirin interact with?", RoutingStatus.UNSUPPORTED, ()),
    ],
)
def test_route_products(query: str, status: RoutingStatus, products: tuple[Product, ...]) -> None:
    route = route_products(normalize_query(query))
    assert route.status is status
    assert route.products == products


def test_routing_is_case_insensitive() -> None:
    assert route_products("HOW SHOULD LIPITOR BE STORED?").status is RoutingStatus.SUPPORTED
    assert route_products("ASPIRIN").status is RoutingStatus.UNSUPPORTED


def test_unknown_medicine_is_ambiguous_not_unsupported() -> None:
    # Only the reviewed known-unsupported list abstains; anything else is ambiguous.
    assert route_products("What does diltiazem do?").status is RoutingStatus.AMBIGUOUS


def test_routing_result_is_immutable() -> None:
    assert ProductRoute.model_config.get("frozen") is True
