"""Product routing derived from the reviewed catalog.

Routing is a pure function over a normalized query: it returns an explicit
:class:`ProductRoute` carrying one of four statuses (supported, mixed,
ambiguous, unsupported) instead of a bare tuple with implicit meaning.

``domain.product_catalog`` is the single authority for the product
boundary: the direct-alias vocabulary (``ProductCatalogEntry.aliases``)
and the known-unsupported abstain list (``KNOWN_UNSUPPORTED_PRODUCTS``).
The compiled matchers below are derived from the catalog at import time, so
onboarding a monograph is one reviewed catalog entry and routing follows
automatically; there is no second vocabulary to keep in sync (ADR-0001).
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import Field

from healthcare_rag.domain.product_catalog import (
    KNOWN_UNSUPPORTED_PRODUCTS,
    PRODUCT_CATALOG,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel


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


def _compile_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    """Compile the reviewed word-boundary matcher for one vocabulary."""
    return re.compile(
        r"\b(" + "|".join(re.escape(term) for term in terms) + r")\b",
        re.IGNORECASE,
    )


#: Per-product direct-alias matchers derived from the catalog's reviewed
#: ``aliases`` vocabulary (single authority, in stable catalog order).
_PRODUCT_PATTERNS: dict[Product, re.Pattern[str]] = {
    entry.product_id: _compile_pattern(entry.aliases) for entry in PRODUCT_CATALOG
}

#: Reviewed abstain vocabulary from the catalog: no supported product named
#: plus one of these -> unsupported (never answer).
_KNOWN_UNSUPPORTED_PRODUCT = _compile_pattern(KNOWN_UNSUPPORTED_PRODUCTS)


def _validate_non_aliases_never_route() -> None:
    """Catalog ``non_aliases`` must never match any product's alias matcher.

    A non-alias is a term that must never route to its product (for example
    Luxturna's disease vocabulary).  The catalog validates within-entry
    disjointness; this closes the cross-entry gap at the routing layer so a
    non-alias can never resolve to ANY supported product.
    """
    for entry in PRODUCT_CATALOG:
        for term in entry.non_aliases:
            for product, pattern in _PRODUCT_PATTERNS.items():
                if pattern.search(term):
                    raise RuntimeError(
                        f"catalog non-alias {term!r} for {entry.product_id.value!r} "
                        f"matches the routing vocabulary of {product.value!r}; "
                        "non-aliases must never route to a supported product"
                    )


_validate_non_aliases_never_route()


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
