"""Trusted supported claim contracts owned by the domain layer.

:class:`SupportedClaim`/:class:`SupportedAnswer` are the only content types
the renderer accepts. A :class:`SupportedClaim` carries *only* validated
citations — there is no ``text`` field, so untrusted generated prose cannot
be carried into a trusted outcome, serialized, or rendered. Display text is
derived deterministically by the renderer from the validated citation
quotes. Construction is confined to the deterministic validator in
:mod:`healthcare_rag.validation.citations`; strict mode rejects foreign
model instances, so an untrusted generated claim instance can never be
passed where a ``SupportedClaim`` is required, and no compatibility
re-export exists from the generation or validation layers.

Structural bounds (``MAX_CLAIMS_PER_ANSWER``, ``MAX_CITATIONS_PER_CLAIM``)
mirror the bounded four-item evidence set produced by retrieval and sit
comfortably above every canonical valid answer; the same limits apply to
the untrusted generation contracts.
"""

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
    """A trusted claim resolved by deterministic validation against evidence.

    Carries only validated citations; the renderer derives the displayed
    text from the validated quotes. No ``text`` field exists, so untrusted
    generated claim prose can never be carried into a trusted outcome.
    """

    citations: tuple[Citation, ...] = Field(min_length=1, max_length=MAX_CITATIONS_PER_CLAIM)


class SupportedAnswer(StrictModel):
    """Trusted answer content: every claim passed exact-span validation.

    This is the content carried by the ``Answered`` final outcome.
    """

    claims: tuple[SupportedClaim, ...] = Field(min_length=1, max_length=MAX_CLAIMS_PER_ANSWER)
