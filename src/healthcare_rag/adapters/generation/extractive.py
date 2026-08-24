"""Extractive answer generator: quote the highest-ranked evidence.

The default, network-free generator. It produces untrusted
:class:`GeneratedClaim`/:class:`GeneratedAnswer` content by quoting the
top-ranked evidence; deterministic validation in
:mod:`healthcare_rag.validation.citations` decides whether anything is
rendered.

Up to three atomic claims are produced — one exact source sentence per
distinct evidence item from the top three ranked items — each with exactly
one bounded citation. Claims carry no bridge prose: the only text is the
fixed attribution frame plus the exact source sentence, so validation can
verify every quote as an exact span. Repeated quotes (the same sentence
selected from duplicate chunks) are emitted once.
"""

from __future__ import annotations

import re

from healthcare_rag.application.errors import ModelOutputInvalid
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")

#: Maximum number of atomic claims (one exact source sentence each).
MAX_CLAIMS = 3


def _best_sentence(query_tokens: set[str], text: str) -> str:
    """Pick the sentence with the most significant query-token overlap.

    Ties resolve to the earliest sentence in the evidence text, so the
    selection is deterministic. When the evidence has no sentence boundary
    the whole text is the quote (bounded by validation's quote length).
    """
    sentences = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    return max(
        sentences or [text],
        key=lambda part: len(query_tokens.intersection(_TOKEN.findall(part.casefold()))),
    )


class ExtractiveAnswerGenerator:
    """Create a conservative answer by quoting the highest-ranked evidence."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Build deterministic exact-span claims from the top evidence.

        One claim per evidence item (up to :data:`MAX_CLAIMS`), each quoting
        that item's best-matching atomic sentence with a single exact-span
        citation. Duplicate normalized quotes are emitted once, so validation
        never sees the same span twice across claims.
        """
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
            raise ModelOutputInvalid("no claims could be extracted from the evidence")
        return GeneratedAnswer(claims=tuple(claims))
