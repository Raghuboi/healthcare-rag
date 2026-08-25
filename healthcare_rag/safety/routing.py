"""Product routing derived from the reviewed catalog."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import Field

from healthcare_rag.domain.catalog import (
    KNOWN_UNSUPPORTED_PRODUCTS,
    PRODUCT_CATALOG,
    Product,
)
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
    """Catalog ``non_aliases`` must never match any product's alias matcher."""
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
    """Classify a normalized query against the supported-product boundary."""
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
