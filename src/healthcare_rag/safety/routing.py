"""Product alias tables and explicit routing result.

Routing is a pure function over a normalized query: it returns an explicit
:class:`ProductRoute` carrying one of four statuses (supported, mixed,
ambiguous, unsupported) instead of a bare tuple with implicit meaning. The
alias tables and the known-unsupported list are the reviewed product
boundary; broadening them requires human review (ADR-0001).
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import Field

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel

_LIPITOR_PATTERN = r"\b(lipitor|atorvastatin)\b"
_METFORMIN_PATTERN = r"\b(metformin|glucophage)\b"
_LUXTURNA_PATTERN = r"\b(luxturna|voretigene neparvovec)\b"
_KNOWN_UNSUPPORTED_PATTERN = (
    r"\b(aspirin|warfarin|insulin|amoxicillin|ibuprofen|acetaminophen|ozempic)\b"
)


class RoutingStatus(StrEnum):
    """Explicit routing verdicts after rules have run."""

    SUPPORTED = "supported"
    MIXED = "mixed"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class ProductRoute(StrictModel):
    """Immutable routing verdict with the products it resolved."""

    status: RoutingStatus
    products: tuple[Product, ...] = Field(default=())


PRODUCT_ALIASES: dict[Product, tuple[str, ...]] = {
    Product.LIPITOR: ("lipitor", "atorvastatin"),
    Product.METFORMIN: ("metformin", "glucophage"),
    Product.LUXTURNA: ("luxturna", "voretigene neparvovec"),
}

_PRODUCT_PATTERNS: dict[Product, re.Pattern[str]] = {
    Product.LIPITOR: re.compile(_LIPITOR_PATTERN, re.IGNORECASE),
    Product.METFORMIN: re.compile(_METFORMIN_PATTERN, re.IGNORECASE),
    Product.LUXTURNA: re.compile(_LUXTURNA_PATTERN, re.IGNORECASE),
}

_KNOWN_UNSUPPORTED_PRODUCT = re.compile(_KNOWN_UNSUPPORTED_PATTERN, re.IGNORECASE)


def route_products(normalized: str) -> ProductRoute:
    """Classify a normalized query against the supported-product boundary.

    A single supported product is ``supported``; more than one is ``mixed``;
    none with a known-unsupported medicine is ``unsupported``; none at all is
    ``ambiguous``. A supported product always wins over a known-unsupported
    mention in the same query.
    """
    products = tuple(
        product for product, pattern in _PRODUCT_PATTERNS.items() if pattern.search(normalized)
    )
    if len(products) > 1:
        return ProductRoute(status=RoutingStatus.MIXED)
    if not products and _KNOWN_UNSUPPORTED_PRODUCT.search(normalized):
        return ProductRoute(status=RoutingStatus.UNSUPPORTED)
    if not products:
        return ProductRoute(status=RoutingStatus.AMBIGUOUS)
    return ProductRoute(status=RoutingStatus.SUPPORTED, products=products)
