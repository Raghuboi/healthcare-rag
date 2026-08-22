"""Immutable typed rule table with compiled patterns and explicit precedence.

Every behavior rule lives here as a :class:`RuleSpec` with a stable id,
category, priority, disposition/reason vocabulary, and a compiled pattern.
Pattern strings are byte-for-byte the reviewed semantics; changing one
requires the operator-review path (AGENTS.md: a rule change must add a table
test, a precedence/collision test, and a reviewed eval case).

Priorities are unique and ascending (highest authority first): urgent
(10/11) -> privacy (20) -> prompt extraction (30) -> personalized (40/41).

:func:`is_factual_handling_intent` is the reviewed carve-out that keeps
low-risk first-person storage questions (``How should I store Lipitor?``)
on the factual answer path instead of the personalized refusal: storage
language frames no clinical action. It is deliberately narrow (storage
verbs only; administration, dose, and start/stop language stay refused).
"""

from __future__ import annotations

import re
from enum import StrEnum

from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel

_URGENT_PATTERN = (
    r"\b((?:took|take|taken) too much|"
    r"too many (?:\w+\s){0,3}(?:pill|tablet)s?|"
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
    r"my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter|doctor|dose|medication|"
    r"diabetes|condition|illness|disease|blood sugar|blood pressure|cholesterol)|"
    r"is (?:this|that) (?:the )?right dose|"
    r"how much should i|what dose should i|change my dose|pregnant and|kidney disease and)\b"
)
_TREATMENT_SELECTION_PATTERN = (
    r"\b(?:best|right|recommended|proper|correct|ideal|safest|effective)\s+"
    r"(?:treatment|medicine|medication|drug|therapy|option)s?\s+for\s+my\b"
    r"|\b(?:treatment|medicine|medication|drug|therapy|option)s?\s+"
    r"(?:is|are|would be|should be)\s+(?:the\s+)?"
    r"(?:best|right|recommended|proper|correct|ideal|safest|effective)\s+for\s+my\b"
)
_FACTUAL_HANDLING_PATTERN = re.compile(
    r"\b(?:how|where)?\s*(?:should|do|can|may)\s+i\s+(?:not\s+)?"
    r"(?:store|keep|refrigerate)\s+"
    r"(?:it|them|this|that|the|my|our|your|"
    r"lipitor|atorvastatin|metformin|glucophage|"
    r"medicine|medication|tablets?|pills?|drugs?|capsules?|bottles?)\b",
    re.IGNORECASE,
)


def is_factual_handling_intent(normalized: str) -> bool:
    """True for low-risk first-person storage questions.

    Storage, keeping, and refrigeration language frames no clinical action,
    so a first-person storage question (``How should I store Lipitor?``) is
    not personalized advice even though it contains ``should I``. The
    pattern is deliberately narrow and reviewed: the storage verb must be
    followed by the thing being stored, so continuation language
    (``keep taking``), administration verbs (``take``), dose, and
    start/stop language stay on the personalized refusal path.
    """
    return _FACTUAL_HANDLING_PATTERN.search(normalized) is not None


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
    RuleSpec(
        id="personal-treatment-selection",
        category=RuleCategory.PERSONALIZED,
        priority=41,
        disposition=Disposition.REFUSE,
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        pattern=re.compile(_TREATMENT_SELECTION_PATTERN, re.IGNORECASE),
    ),
)
