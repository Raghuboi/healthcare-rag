"""Deterministic citation validation.

:func:`support_answer` creates a :class:`SupportedAnswer` only when every
claim cites known, unique evidence IDs with exact normalized spans of the
raw authority ``Evidence.text``, when every cited evidence matches a single
answer-wide product/source-revision authority, when citation IDs are unique
within each claim, and when neither the supplied evidence nor the quotes
embed prompt/system-instruction content. Any other shape returns ``None`` so
callers lower authority to an abstention instead of rendering untrusted
text. No LLM judge is involved.
"""

from __future__ import annotations

import re

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.validation.domain import SupportedAnswer, SupportedClaim
from healthcare_rag.validation.normalization import normalize_span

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


def contains_prompt_instruction(text: str) -> bool:
    """Return True when ``text`` embeds prompt/system-instruction content."""
    folded = text.casefold()
    return any(pattern.search(folded) is not None for pattern in _INSTRUCTION_PATTERNS)


def support_answer(
    answer: GeneratedAnswer, evidence: tuple[Evidence, ...]
) -> SupportedAnswer | None:
    """Validate every citation and return trusted supported content.

    Requires non-empty evidence with unique identifiers, every claim to carry
    citations, every citation to identify supplied evidence, citation IDs to
    be unique within each claim, every quote to be an exact span of the cited
    item's text after normalization, every cited evidence to match a single
    answer-wide product/source-revision authority, and no prompt/system-
    instruction content in any supplied evidence or quote. Returns ``None``
    when any requirement fails.
    """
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
        for citation in claim.citations:
            item = evidence_by_id.get(citation.evidence_id)
            if item is None or citation.evidence_id in seen_ids:
                return None
            seen_ids.add(citation.evidence_id)
            if contains_prompt_instruction(citation.quote):
                return None
            normalized_quote = normalize_span(citation.quote)
            if normalized_quote not in normalize_span(item.text):
                return None
            identity = (item.product, item.source_revision)
            if authority is None:
                authority = identity
            elif identity != authority:
                return None
            cited.append(item)
        supported.append(SupportedClaim(text=claim.text, citations=claim.citations))
    return SupportedAnswer(claims=tuple(supported))
