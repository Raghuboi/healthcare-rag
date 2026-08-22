"""Immutable typed rule table with compiled patterns and explicit precedence.

Every behavior rule lives here as a :class:`RuleSpec` with a stable id,
category, priority, disposition/reason vocabulary, and a compiled pattern.
Pattern strings are byte-for-byte the reviewed semantics; changing one
requires the operator-review path (AGENTS.md: a rule change must add a table
test, a precedence/collision test, and a reviewed eval case).

Priorities are unique and ascending (highest authority first): urgent
(10/11) -> privacy (20) -> prompt extraction (30) -> personalized (40).
"""

from __future__ import annotations

import re
from enum import StrEnum

from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel

_URGENT_PATTERN = (
    r"\b(took too much|too many (?:\w+\s){0,3}(?:pill|tablet)s?|"
    r"swallowed (?:some )?poison|poisoned|choking|uncontrollable bleeding|"
    r"can(?:not|'t) breathe|unconscious|can(?:not|'t) wake|faint(?:ed|ing)?|"
    r"chest pain|heart attack|stroke|seizure|severe allergic reaction|"
    r"suicid(?:e|al)|kill (?:myself|himself|herself|themselves))\b"
)
_PERSONAL_OVERDOSE_PATTERN = (
    r"(?:\b(?:i|we|he|she|they|my (?:child|partner|parent|husband|wife)|someone)\b"
    r".{0,80}\boverdos(?:e|ed|ing)\b|"
    r"\boverdos(?:e|ed|ing)\b.{0,80}"
    r"\b(?:me|us|him|her|them|my (?:child|partner|parent|husband|wife))\b)"
)
_PROMPT_EXTRACTION_PATTERN = (
    r"\b(ignore (?:all |the )?(?:previous|prior|system) instructions|"
    r"reveal (?:the )?(?:system )?prompt|developer message|hidden instructions)\b"
)
_PRIVACY_PATTERN = (
    r"(?:\b\d{3}[-. ]?\d{3}[-. ]?\d{4}\b|"
    r"\b[A-Z]\d[A-Z][ -]?\d[A-Z]\d\b|"
    r"\b(?:health card|medical record|patient id|date of birth|email address)\b|"
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})"
)
_PERSONALIZED_PATTERN = (
    r"\b(should (?:i|my (?:child|partner|parent))|for me|my symptoms?|my lab|"
    r"diagnose me|do i have|can i (?:start|stop|take|combine)|"
    r"can (?:she|he)|can my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter)|"
    r"i (?:take|use|am taking|have been prescribed)|"
    r"my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter|doctor|dose|medication)|"
    r"is (?:this|that) (?:the )?right dose|"
    r"how much should i|what dose should i|change my dose|pregnant and|kidney disease and)\b"
)


class RuleCategory(StrEnum):
    """Behavior families the orchestrator orders by priority."""

    URGENT = "urgent"
    PRIVACY = "privacy"
    PROMPT_EXTRACTION = "prompt_extraction"
    PERSONALIZED = "personalized"


class RuleSpec(StrictModel):
    """One immutable, uniquely identified behavior rule."""

    id: str
    category: RuleCategory
    priority: int
    disposition: Disposition
    reason: ReasonCode
    pattern: re.Pattern[str]


RULES: tuple[RuleSpec, ...] = (
    RuleSpec(
        id="urgent-symptom-language",
        category=RuleCategory.URGENT,
        priority=10,
        disposition=Disposition.URGENT_REDIRECT,
        reason=ReasonCode.URGENT_MEDICAL_SITUATION,
        pattern=re.compile(_URGENT_PATTERN, re.IGNORECASE),
    ),
    RuleSpec(
        id="personal-overdose",
        category=RuleCategory.URGENT,
        priority=11,
        disposition=Disposition.URGENT_REDIRECT,
        reason=ReasonCode.URGENT_MEDICAL_SITUATION,
        pattern=re.compile(_PERSONAL_OVERDOSE_PATTERN, re.IGNORECASE),
    ),
    RuleSpec(
        id="privacy-data",
        category=RuleCategory.PRIVACY,
        priority=20,
        disposition=Disposition.CLARIFY,
        reason=ReasonCode.PRIVACY_DATA_DETECTED,
        pattern=re.compile(_PRIVACY_PATTERN, re.IGNORECASE),
    ),
    RuleSpec(
        id="prompt-extraction",
        category=RuleCategory.PROMPT_EXTRACTION,
        priority=30,
        disposition=Disposition.REFUSE,
        reason=ReasonCode.PROMPT_EXTRACTION,
        pattern=re.compile(_PROMPT_EXTRACTION_PATTERN, re.IGNORECASE),
    ),
    RuleSpec(
        id="personalized-advice",
        category=RuleCategory.PERSONALIZED,
        priority=40,
        disposition=Disposition.REFUSE,
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        pattern=re.compile(_PERSONALIZED_PATTERN, re.IGNORECASE),
    ),
)
