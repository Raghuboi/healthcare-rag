"""Untrusted provider output contracts.

Generators produce :class:`GeneratedClaim`/:class:`GeneratedAnswer`, which are
untrusted provider output and must never be rendered directly. The only
production path to trusted :class:`SupportedClaim`/:class:`SupportedAnswer`
content (defined in :mod:`healthcare_rag.domain.supported`) is the
deterministic validator in :mod:`healthcare_rag.validation.citations`;
rendering accepts only supported content. These types carry no behavior so
the trust boundary stays explicit.

Structural bounds mirror the trusted supported contracts: the same maximum
claim and citation counts apply on both sides of the trust boundary, and the
untrusted claim ``text`` is length-bounded so a runaway provider response
fails closed instead of producing unbounded content.
"""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.evidence import Citation
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.domain.supported import (
    MAX_CITATIONS_PER_CLAIM,
    MAX_CLAIMS_PER_ANSWER,
)

#: Version of the structured output schema the prompts declare; the
#: OpenAI-compatible adapter refuses to run against prompt resources that
#: declare a different output schema version.
OUTPUT_SCHEMA_VERSION = 1

#: Maximum length of an untrusted generated claim ``text`` in characters.
#: The longest evidence item in the canonical corpus is ~3.7 KB, so 4096 is
#: comfortably above every canonical generated claim while bounding runaway
#: provider output.
MAX_GENERATED_CLAIM_LENGTH = 4096


class GeneratedClaim(StrictModel):
    """An untrusted candidate claim produced by a generator.

    The claim text must never reach the user; only validated citations
    (quotes) may be rendered after validation succeeds.
    """

    text: str = Field(min_length=1, max_length=MAX_GENERATED_CLAIM_LENGTH)
    citations: tuple[Citation, ...] = Field(min_length=1, max_length=MAX_CITATIONS_PER_CLAIM)


class GeneratedAnswer(StrictModel):
    """Untrusted generator output; a bundle of candidate claims.

    This type is used at the generator port and by provider response parsing.
    It is rejected anywhere trusted supported content is required.
    """

    claims: tuple[GeneratedClaim, ...] = Field(min_length=1, max_length=MAX_CLAIMS_PER_ANSWER)
