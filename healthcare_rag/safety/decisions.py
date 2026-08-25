"""Typed policy decisions produced before any external dependency is called."""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.outcomes import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel


class PolicyDecision(StrictModel):
    """The policy's routing verdict before any external dependency is called."""

    disposition: Disposition
    reason: ReasonCode
    products: tuple[Product, ...] = Field(default=())
    message: str
