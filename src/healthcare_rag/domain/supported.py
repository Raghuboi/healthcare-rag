"""Trusted supported claim contracts owned by the domain layer.

:class:`SupportedClaim`/:class:`SupportedAnswer` are the only content types
the renderer accepts. Construction is confined to the deterministic
validator in :mod:`healthcare_rag.validation.citations`; strict mode rejects
foreign model instances, so an untrusted generated claim instance can never
be passed where a ``SupportedClaim`` is required, and no compatibility
re-export exists from the generation or validation layers.
"""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.evidence import Citation
from healthcare_rag.domain.strict import StrictModel


class SupportedClaim(StrictModel):
    """A trusted claim resolved by deterministic validation against evidence."""

    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = Field(min_length=1)


class SupportedAnswer(StrictModel):
    """Trusted answer content: every claim passed exact-span validation.

    This is the content carried by the ``Answered`` final outcome.
    """

    claims: tuple[SupportedClaim, ...] = Field(min_length=1)
