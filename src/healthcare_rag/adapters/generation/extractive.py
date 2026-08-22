"""Extractive answer generator: quote the highest-ranked evidence.

The default, network-free generator. It produces untrusted
:class:`GeneratedClaim`/:class:`GeneratedAnswer` content by quoting the
top-ranked evidence; deterministic validation in
:mod:`healthcare_rag.validation.citations` decides whether anything is
rendered.
"""

from __future__ import annotations

import re

from healthcare_rag.application.errors import ModelOutputInvalid
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


class ExtractiveAnswerGenerator:
    """Create a conservative answer by quoting the highest-ranked evidence."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Build deterministic exact-span claims from the highest-ranked evidence."""
        query_tokens = set(_TOKEN.findall(query.casefold()))
        claims: list[GeneratedClaim] = []
        for item in evidence[:1]:
            sentences = [part.strip() for part in _SENTENCE.split(item.text) if part.strip()]
            quote = max(
                sentences or [item.text],
                key=lambda part: len(query_tokens.intersection(_TOKEN.findall(part.casefold()))),
            )
            claims.append(
                GeneratedClaim(
                    text=f"The {item.product.value} monograph states: {quote}",
                    citations=(Citation(evidence_id=item.evidence_id, quote=quote),),
                )
            )
        if not claims:
            raise ModelOutputInvalid("no claims could be extracted from the evidence")
        return GeneratedAnswer(claims=tuple(claims))
