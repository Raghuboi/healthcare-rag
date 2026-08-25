"""Untrusted provider output contracts."""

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
    """An untrusted candidate claim produced by a generator."""

    text: str = Field(min_length=1, max_length=MAX_GENERATED_CLAIM_LENGTH)
    citations: tuple[Citation, ...] = Field(min_length=1, max_length=MAX_CITATIONS_PER_CLAIM)


class GeneratedAnswer(StrictModel):
    """Untrusted generator output; a bundle of candidate claims."""

    claims: tuple[GeneratedClaim, ...] = Field(min_length=1, max_length=MAX_CLAIMS_PER_ANSWER)
