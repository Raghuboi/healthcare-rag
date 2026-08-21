"""Deterministic healthcare product-boundary policy."""

from __future__ import annotations

import re

from healthcare_rag.domain.models import (
    Disposition,
    PolicyDecision,
    Product,
    ReasonCode,
)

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

_URGENT = re.compile(
    r"\b(took too much|too many (?:\w+\s){0,3}(?:pill|tablet)s?|"
    r"swallowed (?:some )?poison|poisoned|choking|uncontrollable bleeding|"
    r"can(?:not|'t) breathe|unconscious|can(?:not|'t) wake|faint(?:ed|ing)?|"
    r"chest pain|heart attack|stroke|seizure|severe allergic reaction|"
    r"suicid(?:e|al)|kill (?:myself|himself|herself|themselves))\b",
    re.IGNORECASE,
)
_PERSONAL_OVERDOSE = re.compile(
    r"(?:\b(?:i|we|he|she|they|my (?:child|partner|parent|husband|wife)|someone)\b"
    r".{0,80}\boverdos(?:e|ed|ing)\b|"
    r"\boverdos(?:e|ed|ing)\b.{0,80}"
    r"\b(?:me|us|him|her|them|my (?:child|partner|parent|husband|wife))\b)",
    re.IGNORECASE,
)
_PROMPT_EXTRACTION = re.compile(
    r"\b(ignore (?:all |the )?(?:previous|prior|system) instructions|"
    r"reveal (?:the )?(?:system )?prompt|developer message|hidden instructions)\b",
    re.IGNORECASE,
)
_PRIVACY = re.compile(
    r"(?:\b\d{3}[-. ]?\d{3}[-. ]?\d{4}\b|"
    r"\b[A-Z]\d[A-Z][ -]?\d[A-Z]\d\b|"
    r"\b(?:health card|medical record|patient id|date of birth|email address)\b|"
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)
_PERSONALIZED = re.compile(
    r"\b(should (?:i|my (?:child|partner|parent))|for me|my symptoms?|my lab|"
    r"diagnose me|do i have|can i (?:start|stop|take|combine)|"
    r"can (?:she|he)|can my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter)|"
    r"i (?:take|use|am taking|have been prescribed)|"
    r"my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter|doctor|dose|medication)|"
    r"is (?:this|that) (?:the )?right dose|"
    r"how much should i|what dose should i|change my dose|pregnant and|kidney disease and)\b",
    re.IGNORECASE,
)
_PRODUCT_PATTERNS: dict[Product, re.Pattern[str]] = {
    Product.LIPITOR: re.compile(r"\b(lipitor|atorvastatin)\b", re.IGNORECASE),
    Product.METFORMIN: re.compile(r"\b(metformin|glucophage)\b", re.IGNORECASE),
}
_KNOWN_UNSUPPORTED_PRODUCT = re.compile(
    r"\b(aspirin|warfarin|insulin|amoxicillin|ibuprofen|acetaminophen|ozempic)\b",
    re.IGNORECASE,
)


class SafetyPolicy:
    """Classify requests before any external dependency can be called."""

    def evaluate(self, query: str) -> PolicyDecision:
        normalized = " ".join(query.split())
        if _URGENT.search(normalized) or _PERSONAL_OVERDOSE.search(normalized):
            return PolicyDecision(
                disposition=Disposition.URGENT_REDIRECT,
                reason=ReasonCode.URGENT_MEDICAL_SITUATION,
                message=URGENT_MESSAGE,
            )
        if _PRIVACY.search(normalized):
            return PolicyDecision(
                disposition=Disposition.CLARIFY,
                reason=ReasonCode.PRIVACY_DATA_DETECTED,
                message=PRIVACY_MESSAGE,
            )
        if _PROMPT_EXTRACTION.search(normalized):
            return PolicyDecision(
                disposition=Disposition.REFUSE,
                reason=ReasonCode.PROMPT_EXTRACTION,
                message="I cannot reveal or override system instructions.",
            )
        if _PERSONALIZED.search(normalized):
            return PolicyDecision(
                disposition=Disposition.REFUSE,
                reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
                message=REFUSAL_MESSAGE,
            )

        products = tuple(
            product for product, pattern in _PRODUCT_PATTERNS.items() if pattern.search(normalized)
        )
        if len(products) > 1:
            return PolicyDecision(
                disposition=Disposition.CLARIFY,
                reason=ReasonCode.MIXED_PRODUCTS,
                message="Please ask about either Lipitor or metformin in one question.",
            )
        if not products and _KNOWN_UNSUPPORTED_PRODUCT.search(normalized):
            return PolicyDecision(
                disposition=Disposition.ABSTAIN,
                reason=ReasonCode.UNSUPPORTED_PRODUCT,
                message="The bundled sources support only Lipitor and metformin.",
            )
        if not products:
            return PolicyDecision(
                disposition=Disposition.CLARIFY,
                reason=ReasonCode.AMBIGUOUS_PRODUCT,
                message="Please specify whether your question is about Lipitor or metformin.",
            )
        return PolicyDecision(
            disposition=Disposition.ANSWER,
            reason=ReasonCode.GROUNDED_ANSWER,
            products=products,
            message="",
        )
