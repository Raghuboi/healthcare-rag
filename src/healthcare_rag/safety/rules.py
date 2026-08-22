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
verbs only; administration, dose, and start/stop language stay refused)
and it is fail-closed BY CONSTRUCTION: after the matched storage phrase is
removed, the remainder is tokenized and every token must belong to a
reviewed benign-storage allowlist (function words, storage vocabulary,
product/object words, utterance words). Any unrecognized word — a
pregnancy/condition/symptom/family/dose/medication-action word or anything
else not on the list — refuses without needing to be enumerated. This is
a reviewed deterministic wordlist, not NLU; the full contract lives in
the safety phrase matrix document.

Contraction and Unicode handling happens once, in ``normalize_query``
(``n't`` expands to ``not``, so ``shouldn't I`` reaches the rules as
``should not i``; NFKC plus a small reviewed Cyrillic/Greek lookalike fold
collapses homoglyphs to ASCII). The personalized pattern therefore
tolerates an optional ``not`` between the negated modals (``should``,
``can``, ``do``, ``would``, ``could``) and ``i``, and the storage carve-out
accepts the same inserted ``not`` so a negated-modal storage question
(``Shouldn't I store Lipitor?``) keeps its factual-handling answer.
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
    r"can(?:not|'t| not) breathe|unconscious|can(?:not|'t| not) wake|faint(?:ed|ing)?|"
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
    r"\b(should(?: not)? (?:i|my (?:child|partner|parent))|for me|my symptoms?|my lab|"
    r"diagnose me|do(?: not)? i (?:have|need)|can(?: not)? i (?:start|stop|take|combine)|"
    r"would(?: not)? i|could(?: not)? i|"
    r"can (?:she|he)|can my (?:child|partner|parent|husband|wife|mom|dad|mother|father|son|daughter)|"
    r"i (?:take|use|am taking|have been prescribed|have not taken)|"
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
    r"\b(?:how|where)?\s*(?:should|do|can|may|would|could)(?:\s+not)?\s+i\s+(?:not\s+)?"
    r"(?:store|keep|refrigerate)\s+"
    r"(?:it|them|this|that|the|my|our|your|"
    r"lipitor|atorvastatin|metformin|glucophage|"
    r"medicine|medication|tablets?|pills?|drugs?|capsules?|bottles?)\b",
    re.IGNORECASE,
)
#: Reviewed benign-storage vocabulary (v9 Plan 002 structural fix).
#:
#: The storage carve-out fires only when EVERY token outside the matched
#: storage phrase is in this set (or the remainder is empty). The set is
#: deliberately small and reviewed: function words, storage vocabulary,
#: product/object words, and utterance words. Anything else — pregnancy,
#: conditions, symptoms, family members, doses, medication-action wording,
#: and any unknown word — is NOT here, so it refuses by construction
#: without being enumerated. ``n't`` never appears as a token: the
#: tokenizer expands it to ``not`` first. Deliberate exclusions (fail-closed
#: and documented in docs/safety-phrase-matrix.md): ``children`` (so "away
#: from children" refuses), ``doctor`` (so "My doctor says store Lipitor in
#: the fridge" refuses), ``take``/``taken``/``taking`` (medication-action
#: wording), and every dose/condition/symptom/family word. ``vitamins`` is
#: included so "How should I store my vitamins?" keeps its reviewed
#: ambiguous-product clarify outcome (a benign object word; any personal
#: context still refuses). ``from`` and ``outside`` are required by the
#: probe battery ("away from light", "if it is hot outside?" must answer)
#: and introduce no personal-context risk.
_STORAGE_ALLOWLIST: frozenset[str] = frozenset(
    {
        # function words
        "a",
        "an",
        "the",
        "and",
        "or",
        "if",
        "it",
        "is",
        "are",
        "was",
        "were",
        "should",
        "can",
        "may",
        "do",
        "does",
        "did",
        "not",
        "how",
        "where",
        "what",
        "when",
        "why",
        "in",
        "at",
        "on",
        "to",
        "of",
        "for",
        "with",
        "without",
        "before",
        "after",
        "during",
        "while",
        "always",
        "never",
        "please",
        "me",
        "my",
        "our",
        "your",
        "its",
        "them",
        "this",
        "that",
        "these",
        "those",
        "i",
        "we",
        "you",
        "no",
        "yes",
        "from",
        "outside",
        # storage vocabulary
        "store",
        "stored",
        "storing",
        "keep",
        "keeping",
        "kept",
        "refrigerate",
        "refrigerated",
        "refrigerating",
        "fridge",
        "refrigerator",
        "refrigerators",
        "room",
        "temperature",
        "cool",
        "dry",
        "place",
        "places",
        "light",
        "sunlight",
        "moisture",
        "heat",
        "hot",
        "cold",
        "warm",
        "container",
        "containers",
        "original",
        "bottle",
        "bottles",
        "cabinet",
        "cabinets",
        "bathroom",
        "medicine",
        "shelf",
        "shelves",
        "counter",
        "counters",
        "drawer",
        "drawers",
        "packaging",
        "blister",
        "pack",
        "pharmacy",
        "bag",
        "box",
        "boxes",
        "lid",
        "lids",
        "cap",
        "caps",
        "closed",
        "upright",
        "away",
        "out",
        "reach",
        "travel",
        "traveling",
        "travelling",
        "trip",
        "vacation",
        # product / object words
        "lipitor",
        "atorvastatin",
        "metformin",
        "glucophage",
        "medication",
        "tablet",
        "tablets",
        "pill",
        "pills",
        "drug",
        "drugs",
        "capsule",
        "capsules",
        "vitamin",
        "vitamins",
        # utterance words (e.g. "It says store at room temperature.")
        "say",
        "says",
        "said",
    }
)


def _tokenize_remainder(text: str) -> tuple[str, ...]:
    """Lowercase letter tokens with deterministic contraction handling.

    ``n't`` expands to ``not`` (so ``don't`` -> ``do not``, ``can't`` ->
    ``can not``; normalization has already expanded contractions, so this
    is a no-op in practice), remaining apostrophes are dropped (``it's`` ->
    ``its``, ``children's`` -> ``childrens``), and every other non-letter
    character is a separator. Each token is checked verbatim against the
    allowlist, so an unknown word — including an unlisted inflection or a
    misspelling — can never pass the carve-out (fail-closed by
    construction).
    """
    expanded = text.lower().replace("n't", " not ").replace("'", "")
    return tuple(re.findall(r"[a-z]+", expanded))


def is_factual_handling_intent(normalized: str) -> bool:
    """True only for a storage question whose whole remainder is benign.

    Storage, keeping, and refrigeration language frames no clinical action,
    so a first-person storage question (``How should I store Lipitor?``) is
    not personalized advice even though it contains ``should I``. The
    carve-out is deliberately narrow and reviewed: the storage verb must be
    followed by the thing being stored (so continuation language
    (``keep taking``), administration verbs (``take``), dose, and
    start/stop language never match), AND every word left outside the
    storage phrase must be in the reviewed benign-storage allowlist
    (:data:`_STORAGE_ALLOWLIST`). Any unrecognized token (pregnancy, a
    condition or symptom name, a family member, a dose, a medication
    action, or any other word) refuses: the carve-out is fail-closed by
    construction, so unknown vocabulary needs no enumeration.
    """
    match = _FACTUAL_HANDLING_PATTERN.search(normalized)
    if match is None:
        return False
    remainder = normalized[: match.start()] + normalized[match.end() :]
    return all(token in _STORAGE_ALLOWLIST for token in _tokenize_remainder(remainder))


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
