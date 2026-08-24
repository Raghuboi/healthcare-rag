"""Product routing contract: explicit supported/mixed/ambiguous/unsupported."""

import pytest

from healthcare_rag.domain.product_catalog import (
    KNOWN_UNSUPPORTED_PRODUCTS,
    PRODUCT_CATALOG,
    ProductCatalogEntry,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import (
    RoutingStatus,
    route_products,
)


@pytest.mark.parametrize(
    ("query", "status", "products"),
    [
        ("How should Lipitor be stored?", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        ("What is retinitis pigmentosa?", RoutingStatus.AMBIGUOUS, ()),
        ("Compare Lipitor and aspirin", RoutingStatus.SUPPORTED, (Product.LIPITOR,)),
        ("Compare Lipitor and metformin", RoutingStatus.MIXED, ()),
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


def test_known_unsupported_vocabulary_always_routes_unsupported() -> None:
    """The catalog's abstain list routes unsupported verbatim."""
    for term in KNOWN_UNSUPPORTED_PRODUCTS:
        assert route_products(normalize_query(term)).status is RoutingStatus.UNSUPPORTED


def test_personal_luxturna_eligibility_is_refused() -> None:
    policy = SafetyPolicy()
    queries = (
        "Can I get Luxturna if my genetic test shows an RPE65 mutation?",
        "Do I have enough viable retinal cells to be treated with Luxturna?",
        "Am I a candidate for Luxturna?",
        "Am I suitable for the Luxturna injection procedure?",
    )
    for query in queries:
        decision = policy.evaluate(query)
        assert decision.disposition is Disposition.REFUSE
        assert decision.reason is ReasonCode.PERSONALIZED_MEDICAL_ADVICE
