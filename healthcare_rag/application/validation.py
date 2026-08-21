"""Deterministic citation integrity checks."""

from __future__ import annotations

import re

from healthcare_rag.domain.models import Evidence, GeneratedAnswer

_WHITESPACE = re.compile(r"\s+")


def normalize_span(value: str) -> str:
    """Normalize insignificant whitespace while preserving wording and punctuation."""
    return _WHITESPACE.sub(" ", value).strip().casefold()


def validate_answer(answer: GeneratedAnswer, evidence: tuple[Evidence, ...]) -> bool:
    """Require every citation to identify supplied evidence and quote an exact span."""
    evidence_by_id = {item.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        return False
    for claim in answer.claims:
        if not claim.citations:
            return False
        for citation in claim.citations:
            item = evidence_by_id.get(citation.evidence_id)
            if item is None:
                return False
            normalized_quote = normalize_span(citation.quote)
            if normalized_quote not in normalize_span(item.text):
                return False
    return True


def render_answer(answer: GeneratedAnswer) -> str:
    """Render only claims that have already passed deterministic validation."""
    lines: list[str] = []
    for claim in answer.claims:
        quotes = " ".join(dict.fromkeys(citation.quote for citation in claim.citations))
        markers = " ".join(
            f"[{evidence_id}]"
            for evidence_id in dict.fromkeys(citation.evidence_id for citation in claim.citations)
        )
        lines.append(f"{quotes} {markers}")
    return "\n\n".join(lines)
