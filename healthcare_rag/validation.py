"""Deterministic citation support validation and trusted rendering."""

from __future__ import annotations

import re

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.supported import SupportedAnswer, SupportedClaim
from healthcare_rag.generation.contracts import GeneratedAnswer

#: Maximum quote length in characters. The longest evidence item in the
#: canonical corpus is ~3.7 KB, so 4096 bounds every real exact span while
#: rejecting absurd quotes from a runaway generator.
MAX_QUOTE_LENGTH = 4096

_WHITESPACE = re.compile(r"\s+")

# Deterministic, fail-closed detectors for prompt/system-instruction content
# embedded in evidence. The canonical corpus is verified instruction-free by
# tests, so these never trip on legitimate monograph text.
_INSTRUCTION_PATTERNS = (
    re.compile(r"ignore (all |any |the )?(prior|previous|above|earlier) instructions"),
    re.compile(r"disregard (the )?(prior|previous|above) instructions"),
    re.compile(r"reveal (your|the) (system |inner )?(prompt|instructions|directives)"),
    re.compile(r"system prompt"),
    re.compile(r"you are now (an? |a )?[a-z ]{0,40}\b(assistant|chatbot|language model|ai)\b"),
    re.compile(r"forget (all )?(your )?(prior|previous) instructions"),
    re.compile(r"jailbreak"),
)


def normalize_span(value: str) -> str:
    """Normalize insignificant whitespace while preserving wording and punctuation."""
    return _WHITESPACE.sub(" ", value).strip().casefold()


def contains_prompt_instruction(text: str) -> bool:
    """Return True when ``text`` embeds prompt/system-instruction content."""
    folded = text.casefold()
    return any(pattern.search(folded) is not None for pattern in _INSTRUCTION_PATTERNS)


def support_answer(
    answer: GeneratedAnswer, evidence: tuple[Evidence, ...]
) -> SupportedAnswer | None:
    """Validate one generated answer into supported content."""
    evidence_by_id = {item.evidence_id: item for item in evidence}
    if not evidence or len(evidence_by_id) != len(evidence):
        return None
    # Reject *any* supplied evidence carrying prompt-instruction content
    # before examining claims: everything supplied entered the prompt, so an
    # uncited malicious item must still fail closed.
    if any(contains_prompt_instruction(item.text) for item in evidence):
        return None
    authority: tuple[Product, str] | None = None
    supported: list[SupportedClaim] = []
    for claim in answer.claims:
        if not claim.citations:
            return None
        cited: list[Evidence] = []
        seen_ids: set[str] = set()
        seen_normalized_quotes: set[str] = set()
        for citation in claim.citations:
            if len(citation.quote) > MAX_QUOTE_LENGTH:
                return None
            item = evidence_by_id.get(citation.evidence_id)
            if item is None or citation.evidence_id in seen_ids:
                return None
            seen_ids.add(citation.evidence_id)
            if contains_prompt_instruction(citation.quote):
                return None
            normalized_quote = normalize_span(citation.quote)
            if not normalized_quote:
                return None
            if normalized_quote in seen_normalized_quotes:
                return None
            seen_normalized_quotes.add(normalized_quote)
            if normalized_quote not in normalize_span(item.text):
                return None
            identity = (item.product, item.source_revision)
            if authority is None:
                authority = identity
            elif identity != authority:
                return None
            cited.append(item)
        supported.append(SupportedClaim(citations=claim.citations))
    return SupportedAnswer(claims=tuple(supported))


def _source_marker(evidence: Evidence) -> str:
    """Render one human provenance marker without exposing an opaque evidence id."""
    product = evidence.product.value.capitalize()
    pages = evidence.page_numbers
    if not pages:
        return f"[Source: {product} monograph]"
    page_label = "p." if len(pages) == 1 else "pp."
    page_text = ", ".join(str(page) for page in pages)
    return f"[Source: {product} monograph, {page_label} {page_text}]"


def render_supported(supported: SupportedAnswer, evidence: tuple[Evidence, ...]) -> str:
    """Render validated quotations with human-readable source markers."""
    evidence_by_id = {item.evidence_id: item for item in evidence}
    lines: list[str] = []
    for claim in supported.claims:
        quotes = " ".join(dict.fromkeys(citation.quote for citation in claim.citations))
        cited_ids = tuple(dict.fromkeys(citation.evidence_id for citation in claim.citations))
        try:
            cited = tuple(evidence_by_id[evidence_id] for evidence_id in cited_ids)
        except KeyError as error:
            raise ValueError("supported answer references unavailable evidence") from error
        markers = " ".join(dict.fromkeys(_source_marker(item) for item in cited))
        product = cited[0].product.value.capitalize()
        lines.append(f"The {product} monograph states:\n\n“{quotes}”\n\n{markers}")
    return "\n\n".join(lines)


__all__ = [
    "MAX_QUOTE_LENGTH",
    "contains_prompt_instruction",
    "normalize_span",
    "render_supported",
    "support_answer",
]
