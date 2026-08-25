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
OUTPUT_SCHEMA_VERSION = 2


class GeneratedClaim(StrictModel):
    """Untrusted citation selections produced by a generator."""

    citations: tuple[Citation, ...] = Field(min_length=1, max_length=MAX_CITATIONS_PER_CLAIM)


class GeneratedAnswer(StrictModel):
    """Untrusted generator output; a bundle of candidate claims."""

    claims: tuple[GeneratedClaim, ...] = Field(min_length=1, max_length=MAX_CLAIMS_PER_ANSWER)
