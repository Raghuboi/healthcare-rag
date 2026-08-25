"""Extractive answer generator: quote the highest-ranked evidence."""

from __future__ import annotations

import re

from healthcare_rag.application.errors import ModelOutputInvalidError
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")

#: Maximum number of atomic claims (one exact source sentence each).
MAX_CLAIMS = 3


def _best_sentence(query_tokens: set[str], text: str) -> str:
    """Pick the sentence with the most significant query-token overlap."""
    sentences = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    return max(
        sentences or [text],
        key=lambda part: len(query_tokens.intersection(_TOKEN.findall(part.casefold()))),
    )


class ExtractiveAnswerGenerator:
    """Create a conservative answer by quoting the highest-ranked evidence."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Build deterministic exact-span claims from the top evidence."""
        query_tokens = set(_TOKEN.findall(query.casefold()))
        claims: list[GeneratedClaim] = []
        seen_quotes: set[str] = set()
        for item in evidence[:MAX_CLAIMS]:
            quote = _best_sentence(query_tokens, item.text)
            normalized = " ".join(quote.casefold().split())
            if normalized in seen_quotes:
                continue
            seen_quotes.add(normalized)
            claims.append(
                GeneratedClaim(
                    text=f"The {item.product.value} monograph states: {quote}",
                    citations=(Citation(evidence_id=item.evidence_id, quote=quote),),
                )
            )
        if not claims:
            raise ModelOutputInvalidError("no claims could be extracted from the evidence")
        return GeneratedAnswer(claims=tuple(claims))
