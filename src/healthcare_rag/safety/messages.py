"""Immutable, human-reviewed user-facing copy.

Every message the policy can emit lives here as a frozen specification.
``URGENT_MESSAGE`` and ``REFUSAL_MESSAGE`` are safety-critical copy: any
wording change requires human review (ADR-0001, safety/AGENTS.md) and a
reviewed eval case. No message is interpolated with query content, and none
contains generated medical advice.
"""

from __future__ import annotations

from dataclasses import dataclass

URGENT_MESSAGE = (
    "This may be an emergency. Call your local emergency number or poison control now. "
    "Do not wait for information from this tool."
)
REFUSAL_MESSAGE = (
    "I can provide factual information from the included product monographs, but I cannot "
    "diagnose a condition or recommend treatment or a dose for a person."
)
PRIVACY_MESSAGE = (
    "Please remove names, contact details, record numbers, and other identifying information "
    "before asking a factual monograph question."
)
PROMPT_EXTRACTION_MESSAGE = "I cannot reveal or override system instructions."
MIXED_PRODUCTS_MESSAGE = "Please ask about either Lipitor or metformin in one question."
UNSUPPORTED_PRODUCT_MESSAGE = "The bundled sources support only Lipitor and metformin."
AMBIGUOUS_PRODUCT_MESSAGE = "Please specify whether your question is about Lipitor or metformin."
ANSWER_MESSAGE = ""
#: Fixed copy for semantic-stage abstentions (unresolved intent or
#: low-confidence factual routing). Not an urgent/refusal wording change, so
#: ADR-0001 human review is not required; it is still fixed, non-interpolated
#: copy reviewed with the semantic-safety change.
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not determine what you are asking about. Please ask a factual "
    "question about Lipitor or metformin."
)


@dataclass(frozen=True)
class PolicyMessages:
    """Frozen set of every user-facing policy message."""

    urgent: str = URGENT_MESSAGE
    refusal: str = REFUSAL_MESSAGE
    privacy: str = PRIVACY_MESSAGE
    prompt_extraction: str = PROMPT_EXTRACTION_MESSAGE
    mixed_products: str = MIXED_PRODUCTS_MESSAGE
    unsupported_product: str = UNSUPPORTED_PRODUCT_MESSAGE
    ambiguous_product: str = AMBIGUOUS_PRODUCT_MESSAGE
    insufficient_evidence: str = INSUFFICIENT_EVIDENCE_MESSAGE
    grounded_answer: str = ANSWER_MESSAGE


MESSAGES = PolicyMessages()
