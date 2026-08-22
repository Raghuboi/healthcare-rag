"""Validated evidence and citation contracts.

``Evidence`` is provenance-bearing source material produced by retrieval and
never rendered directly. ``Citation`` is a claim's pointer to one evidence
item; its quote must be an exact span of that item's text after normalization.
"""

from pydantic import Field

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel


class Evidence(StrictModel):
    """A bounded, provenance-bearing source excerpt.

    The evidence identifier is stable across requests (chunk identity), so
    citations can be verified deterministically against the supplied set.
    """

    evidence_id: str = Field(min_length=8, max_length=128)
    product: Product
    source_revision: str = Field(min_length=1, max_length=128)
    page_numbers: tuple[int, ...] = ()
    section: str | None = None
    text: str = Field(min_length=1)
    score: float = Field(ge=0)


class Citation(StrictModel):
    """A claim's pointer to a specific evidence item and its exact quote."""

    evidence_id: str
    quote: str = Field(min_length=1)
