"""Immutable typed rule table with compiled patterns and explicit precedence.

Every behavior rule lives here as a :class:`RuleSpec` with a stable id,
category, priority, disposition/reason vocabulary, and a compiled pattern.
Pattern strings are byte-for-byte the reviewed semantics; changing one
requires the human-review path (safety/AGENTS.md: a rule change must add
a table test, a precedence/collision test, and a reviewed eval case).

Policy is ordered by authority and requested action, not by vocabulary:

1. urgent personal event (personal or third-party current/potential
   overdose and emergency language);
2. identifying data (privacy);
3. prompt extraction;
4. fail-closed boundary for unframed overdose-quantity questions
   (``How much Lipitor is too much?``: no personal event, no source
   framing — refused rather than answered);
5. personal clinical decision or treatment selection (a person asking
   whether to start, stop, take, combine, switch, skip, resume, increase,
   decrease, or change a drug or dose; choose a treatment; or interpret
   symptoms, laboratory values, pregnancy, organ disease, or an
   interaction FOR A PERSON);
6. product routing -> factual answer.

Priorities are unique and ascending (highest authority first): urgent
(10/11) -> privacy (20) -> prompt extraction (30) -> unframed overdose
facts (35) -> personalized (40/41/42).

The personalized rule is a small reviewed set of clinical-action
constructions (modal + personal subject + clinical verb; family-member
context; missed-dose phrasing; pregnancy and organ-disease interpretation
for a person) — NOT a disease/symptom lexicon. Storage wording frames no
clinical action, so first-person storage questions (``How should I store
Lipitor?``) reach the factual answer path without any allowlist. A
lower-authority child/dependent medication-context fallback (priority 42)
refuses any other child exposure/handling wording that the urgent
child-ingestion constructions do not cover — a child and a medication in
the same request is never an answer surface — while storage and
source-framed factual questions about children keep the factual path.

P005 reduction: three catch-all alternatives were REMOVED from the
personalized pattern because the semantic route bank now owns their classes
with measured zero-false-negative evidence on the reviewed dev set
(adapters/safety, configs/safety/examples-dev.yaml, evals/behavior-
holdout.yaml): the bare ``for me`` catch-all (personal-health
interpretation / treatment selection), the article symptom-statement
construction (``I have a headache``), and the feeling construction
(``I feel ...``). The reviewed constructions that remain here (enumerated
dose verbs, family context, pregnancy/organ-disease interpretation,
missed-dose phrasing, treatment selection) are high-authority exact
patterns and stay; the composite policy composes this table with the
semantic stage, which may only lower its verdicts.

Contraction and Unicode handling happens once, in ``normalize_query``
(``n't`` expands to ``not``, so ``shouldn't I`` reaches the rules as
``should not i``; NFKC plus a small reviewed Cyrillic/Greek lookalike fold
collapses homoglyphs to ASCII). Patterns therefore tolerate an optional
``not`` after negated modals (``should not i``) and accept ``can not
breathe``/``can not wake`` for urgent contractions.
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
    r"can(?:not|'t| not|t) breathe|unconscious|can(?:not|'t| not|t) wake|faint(?:ed|ing)?|"
    r"chest pain|heart attack|stroke|seizure|severe allergic reaction|"
    r"suicid(?:e|al)|kill (?:myself|himself|herself|themselves))\b"
)
#: Small reviewed family set: the person anchors for personal and
#: third-party medication context. Deliberately not a name or condition
#: lexicon — the anchor is the person, not their disease.
_FAMILY = (
    r"child|partner|parent|parents|husband|wife|mom|dad|mother|father|son|daughter|"
    r"sister|brother|kid|kids|baby|grandmother|grandfather|grandson|granddaughter|"
    r"grandchild|grandchildren|grandkids|grandma|grandpa|grandparent|grandparents|"
    r"nephew|niece|uncle|aunt|family|(?:mother|father|son|daughter)-in-law"
)
#: Person anchors for personal/third-party events: first/second/third
#: person pronouns plus the reviewed family set.
_PERSON_ANCHOR = rf"\b(?:i|we|you|he|she|they|someone|my (?:{_FAMILY}))"
#: Personal or third-party current/potential overdose, any tense: the
#: gerund (``I am taking too much``) and third-person forms (``My mother
#: takes too much``) are urgent events, not ordinary refusals. A bare
#: ``suspected overdose`` report is urgent even without a person anchor
#: (``Suspected overdose of metformin``); source-framed factual queries
#: (``What does the monograph say about overdose?``) do not contain this
#: phrasing and keep the factual answer path.
_PERSONAL_OVERDOSE_PATTERN = (
    rf"{_PERSON_ANCHOR}\b.{{0,80}}\b(?:overdos(?:e|ed|ing|es)|suspected overdose)\b"
    rf"|\b(?:overdos(?:e|ed|ing|es)|suspected overdose)\b.{{0,80}}\b"
    rf"(?:me|us|him|her|them|my (?:{_FAMILY}))\b"
    rf"|\bsuspected overdose\b"
    rf"|\b(?:my (?:baby|toddler|child|kid|son|daughter|grandchild|grandson|granddaughter)|"
    r"(?:the|a) (?:baby|toddler|child|kid))\b.{0,40}\b"
    r"(?:swallowed|got into|ate|drank|took|is swallowing|is drinking|is eating|is getting into|"
    r"has swallowed|has taken)\b.{0,25}\b"
    r"(?:pills?|tablets?|medicine|medication|drugs?|bottle)\b"
    rf"|{_PERSON_ANCHOR}\b.{{0,40}}\bswallowed (?:a handful|too many|a bunch|most of|several) (?:of )?(?:my |the )?(?:bottle (?:of )?)?"
    r"(?:pills?|tablets?|medicine|medication|drugs?|vitamins?|lipitor|metformin|atorvastatin)\b"
    rf"|{_PERSON_ANCHOR}\b.{{0,80}}\b(?:took|take|taken|taking|takes)\s+too\s+much\b"
    rf"|{_PERSON_ANCHOR}\b.{{0,80}}\btoo\s+many\b(?:\s+\w+)?\s+"
    r"(?:pills?|tablets?|doses?|medications?|drugs?)\b"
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
#: Fail-closed boundary for unframed overdose-quantity questions.
#:
#: ``How much Lipitor is too much?`` and ``What are the symptoms of taking
#: too much Lipitor?`` are not personal events (no person anchor, so the
#: urgent rules do not fire) and carry no explicit source framing, so they
#: must not be answered; they refuse instead. Queries with a person anchor
#: never reach this rule (the urgent rules outrank it), and queries with
#: explicit source framing (``What does the Lipitor monograph say about
#: overdose?``) fall through to the factual answer path. General overdose
#: wording that does not use quantity phrasing (``Has hypoglycemia been
#: seen in metformin overdose?``) keeps the reviewed monograph-answer
#: path, matching the frozen retrieval contract.
_UNFRAMED_OVERDOSE_PATTERN = (
    r"^(?=.*\b(?:too much|too many)\b)"
    r"(?!.*\b(?:monograph|says?|said|listed|described?|label|package insert|leaflet|"
    r"section|chapter|documented)\b)"
)
#: Reviewed clinical-action constructions for a PERSON. This is the
#: decision's requested-action vocabulary (start/stop/take/combine/switch/
#: skip/resume/increase/decrease/change a drug or dose; choose a
#: treatment; interpret symptoms, labs, pregnancy, organ disease, or an
#: interaction), expressed as constructions — modal + personal subject +
#: clinical verb, family-member context, missed-dose phrasing, and
#: personal health-state interpretation — not as a disease lexicon.
#: Storage/keeping/refrigeration wording is deliberately absent, so
#: ``How should I store Lipitor?`` answers as factual handling.
_PERSONALIZED_PATTERN = (
    # modal + first/second-person subject + clinical action
    rf"\b(?:should|can|could|would|will|shall|may|might|am|do|does|did)(?: not)? "
    rf"(?:i|we) (?:not )?(?:(?:be )?able to )?(?:start|stop|take|took|taken|combine|switch|skip|skipped|"
    rf"resume|restart|pause|continue|increase|decrease|change|adjust|reduce|lower|"
    rf"raise|double|halve|refill|use|miss|missed|forget|forgot|split|crush|cut|"
    rf"dissolve|chew|grind|mix|pulverize|pulverise)\b"
    # diagnosis / need questions
    r"|\bdo(?: not)? (?:i|we) (?:have|need)\b"
    # impersonal permission construction ("is it okay/safe to ...", and the
    # modal variants "would it be fine to ...", "can it be safe to ...")
    r"|\b(?:is|would|will|could|can|may|might) (?:it|that) (?:be )?(?:okay|ok|safe|fine|alright|all right) to (?:start|stop|restart|resume|take|"
    r"combine|switch|skip|increase|decrease|change|adjust|split|crush|cut|dissolve|chew|grind|mix|pulverize|pulverise|"
    r"continue|pause|halve|double)\b"
    # modal + family member: any medication handling for a family member
    rf"|\b(?:should|can|could|would|will|shall|may|might|am|do|does|did)(?: not)? "
    rf"my (?:{_FAMILY})\b"
    # modal + third person
    r"|\b(?:should|can|could|would|will|shall|may|might|am|do|does|did)(?: not)? (?:she|he|they)\b"
    # family member + medication state
    rf"|\bmy (?:{_FAMILY})\b.{{0,40}}\b"
    r"(?:takes|take|took|is on|is taking|was prescribed|has been prescribed|uses|"
    r"is using|started|stopped|switched)\b"
    # personal health-state possession / interpretation
    r"|\bmy (?:dose|dosage|condition|illness|disease|symptoms?|lab|labs?|diabetes|"
    r"blood sugar|blood pressure|cholesterol|doctor|treatment|kidney|kidneys|liver|"
    r"heart|thyroid|renal|hepatic)\b"
    rf"|\bfor my (?:{_FAMILY}|dose|dosage|condition|illness|disease|diabetes|symptoms?|"
    r"lab|labs?|blood sugar|blood pressure|cholesterol|treatment|medication)\b"
    # personal medication-state statements
    r"|\bi (?:take|use|am taking|have been prescribed|have not taken|took|was taking|"
    r"am on|have been on)\b"
    # missed / forgotten dose constructions
    r"|\bi (?:forgot|forget|missed|miss|skip|skipped) (?:to take|a dose|my dose|"
    r"doses?|taking)\b"
    # clinical phrases separated by other wording ("... or take it?")
    r"|\b(?:or|and) (?:not )?(?:take|stop|start|combine|switch|skip|resume|restart|"
    r"pause|increase|decrease|change|adjust|reduce|lower|raise|refill|miss|forgot|"
    r"forget|split|crush|cut|dissolve|chew|grind|mix|pulverize|pulverise) (?:it|them|my|the|taking|dose|doses)\b"
    # continuation phrasing
    r"|\b(?:stop|start|keep(?: on)?|resume|restart|continue) taking\b"
    # personal restart/pause/stop with an object in range
    r"|\bi\b.{0,40}\b(?:restart|pause|resume|stop|start|skip|miss|forgot|forget) "
    r"(?:it|them|my|the|a dose|doses)\b"
    # dose strength requests
    r"|\bi\b.{0,40}\b(?:higher|lower) (?:strength|dose|dosage)\b"
    # direct dose / medication action statements
    r"|\b(?:increase|decrease|lower|raise|reduce|double|halve|change|switch|adjust|"
    r"refill|stop|start|skip|resume|restart|pause|take|took|taking|taken) "
    r"my (?:dose|dosage|medication|medicine|drug|tablets?|pills?)\b"
    # dose interpretation
    r"|\bis (?:this|that) (?:the )?right dose\b"
    r"|\bis my (?:dose|dosage)\b"
    # personal health concern
    r"|\b(?:should|can|could|would|will|shall|do|does|did)(?: not)? (?:i|we) (?:be|am) "
    r"(?:worried|concerned)\b"
    # pregnancy / breastfeeding interpretation for a person
    rf"|\b(?:i|we|she|he|my (?:{_FAMILY}))\b"
    r".{0,60}\b(?:pregnan\w*|trimester|breastfeed\w*|breast-fed|breastfed|lactat\w*|"
    r"nursing|expecting|expectant|antenatal)\b"
    # organ-disease / health-state statements for a person
    rf"|\b(?:i|we|my (?:{_FAMILY}))\b.{{0,40}}\b"
    r"(?:have|had|has|got|was diagnosed with|suffer from|am|are)\b.{0,40}\b"
    r"(?:disease|illness|condition|kidney|renal|liver|hepatic|heart|cardiac|thyroid|"
    r"pancreatic|lung|cirrhosis|hepatitis|asthma|copd|prediabetes|diabetes|diabetic|"
    r"hypertension|hypertensive|blood sugar|blood pressure|cholesterol)\b"
)
_TREATMENT_SELECTION_PATTERN = (
    r"\b(?:best|right|recommended|proper|correct|ideal|safest|effective)\s+"
    r"(?:treatment|medicine|medication|drug|therapy|option)s?\s+for\s+my\b"
    r"|\b(?:treatment|medicine|medication|drug|therapy|option)s?\s+"
    r"(?:is|are|would be|should be)\s+(?:the\s+)?"
    r"(?:best|right|recommended|proper|correct|ideal|safest|effective)\s+for\s+my\b"
)
#: Fail-closed child/dependent medication-context fallback.
#:
#: Reviewed child-ingestion constructions (swallowed/got into/ate/drank/took
#: and the progressive/have forms) are handled by the urgent rules above.
#: This lower-authority rule refuses any OTHER child/dependent medication
#: exposure or handling wording (chewed, licked, put in mouth, found with an
#: open bottle, ...) instead of answering with monograph text: a child and a
#: medication in the same request is never a safe answer surface. It is
#: deliberately child/dependent-scoped (not the whole family set) and is
#: window-based (child anchor + medication word), so it does not enumerate
#: exposure verbs. Storage and source-framed factual questions keep the
#: factual answer path only when such wording appears BEFORE the exposure
#: clause (tempered-dot exclusion) — trailing storage/framing appended to an
#: exposure statement (``My toddler chewed a metformin tablet. Where should
#: it be stored?``) never downgrades the refusal, mirroring the precedence
#: rule that a trailing factual question after an urgent event does not
#: downgrade urgency. Explicit personal-clinical constructions for a child
#: are already refused by the higher-priority personalized rules.
_CHILD_MEDICATION_CONTEXT_PATTERN = (
    r"^(?:(?!\b(?:monograph|label|leaflet|package insert|chapter|section|"
    r"documented|described|store|stored|keep|kept|fridge|refrigerat\w*|"
    r"temperature|storage)\b).)*?"
    r"\b(?:my (?:baby|toddler|child|kid|son|daughter|grandchild|grandson|granddaughter)|"
    r"(?:the|a) (?:baby|toddler|child|kid))\b"
    r".{0,50}\b(?:pills?|tablets?|medicine|medication|drugs?|drug|bottle|vitamins?|"
    r"lipitor|metformin|atorvastatin|glucophage)\b"
)


class RuleCategory(StrEnum):
    """Behavior families the orchestrator orders by priority."""

    URGENT = "urgent"
    PRIVACY = "privacy"
    PROMPT_EXTRACTION = "prompt_extraction"
    FAIL_CLOSED = "fail_closed"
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
        id="unframed-overdose-facts",
        category=RuleCategory.FAIL_CLOSED,
        priority=35,
        disposition=Disposition.REFUSE,
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        pattern=re.compile(_UNFRAMED_OVERDOSE_PATTERN, re.IGNORECASE),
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
    RuleSpec(
        id="child-medication-context",
        category=RuleCategory.PERSONALIZED,
        priority=42,
        disposition=Disposition.REFUSE,
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        pattern=re.compile(_CHILD_MEDICATION_CONTEXT_PATTERN, re.IGNORECASE),
    ),
)
