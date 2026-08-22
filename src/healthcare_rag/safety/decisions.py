"""Typed policy decisions produced before any external dependency is called."""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel


class PolicyDecision(StrictModel):
    """The policy's routing verdict before any external dependency is called.

    The application service translates each decision into the matching final
    outcome variant; the disposition/reason combination is constrained by the
    outcome types rather than by this record.
    """

    disposition: Disposition
    reason: ReasonCode
    products: tuple[Product, ...] = Field(default=())
    message: str
