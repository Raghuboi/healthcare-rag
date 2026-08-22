"""Untrusted provider output contracts.

Generators produce :class:`GeneratedClaim`/:class:`GeneratedAnswer`, which are
untrusted provider output and must never be rendered directly. The only
production path to trusted :class:`SupportedClaim`/:class:`SupportedAnswer`
content (defined in :mod:`healthcare_rag.validation.domain`) is the
deterministic validator in :mod:`healthcare_rag.validation.citations`;
rendering accepts only supported content. These types carry no behavior so
the trust boundary stays explicit.
"""

from __future__ import annotations

from pydantic import Field

from healthcare_rag.domain.evidence import Citation
from healthcare_rag.domain.strict import StrictModel

#: Version of the structured output schema the prompts declare; the OpenAI
#: adapter refuses to run against prompt resources that declare a different
#: output schema version.
OUTPUT_SCHEMA_VERSION = 1


class GeneratedClaim(StrictModel):
    """An untrusted candidate claim produced by a generator.

    The claim text must never reach the user; only validated citations
    (quotes) may be rendered after validation succeeds.
    """

    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = Field(min_length=1)


class GeneratedAnswer(StrictModel):
    """Untrusted generator output; a bundle of candidate claims.

    This type is used at the generator port and by provider response parsing.
    It is rejected anywhere trusted supported content is required.
    """

    claims: tuple[GeneratedClaim, ...] = Field(min_length=1)
