"""Trusted supported claim contracts owned by the domain layer."""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.evidence import Citation
from healthcare_rag.domain.strict import StrictModel

#: Maximum number of claims per supported answer. Retrieval supplies at most
#: four evidence items (``settings.retrieval_limit``); the default generator
#: emits a single claim. Eight is comfortably above every canonical answer.
MAX_CLAIMS_PER_ANSWER = 8

#: Maximum number of citations per supported claim. Duplicate evidence IDs
#: are rejected by the validator, so a claim can cite at most the four
#: supplied evidence items; eight leaves comfortable headroom.
MAX_CITATIONS_PER_CLAIM = 8


class SupportedClaim(StrictModel):
    """A trusted claim resolved by deterministic validation against evidence."""

    citations: tuple[Citation, ...] = Field(min_length=1, max_length=MAX_CITATIONS_PER_CLAIM)


class SupportedAnswer(StrictModel):
    """Trusted answer content: every claim passed exact-span validation.

    This is the content carried by the ``Answered`` final outcome.
    """

    claims: tuple[SupportedClaim, ...] = Field(min_length=1, max_length=MAX_CLAIMS_PER_ANSWER)
