"""Bounded deterministic query planning over reviewed lexical expansion tables.

Plan 007: the original query is mandatory (rank V0) and every variant is a
bounded lexical rewrite produced by pure string tables — no model, no network,
no personal data. Variants append only reviewed surface forms and canonical
monograph section phrases, so product names, numbers, units, negation, urgency,
and prompt-extraction semantics of the original are preserved by construction
(expansion never deletes an original token). Rejected variants: empty,
bag-of-words duplicates, overlong (> ``MAX_VARIANT_TOKENS``), instruction-like
(introducing prompt-extraction vocabulary), or product-changing (an injected
``route`` callable reports a different verdict than the original).

Safety/product routing always runs on the untouched original BEFORE planning:
the caller (application service) resolves products from the original query,
and the planner/retriever is never invoked for blocked, refused, or urgent
requests. The optional ``route`` guard is an additional defense-in-depth
rejection for callers that can supply the routing verdict (the composition
root and the offline harness inject ``safety.routing.route_products``).

Fusion is weighted reciprocal-rank fusion (original weight 1.0, each variant
weight ``VARIANT_WEIGHT``, ``rrf_k`` constant) over independently ranked BM25
lists, deduped by canonical evidence ID with stable ID tie-breaking. The
formula intentionally matches the reviewed ``retrieval/fusion.py`` primitive
(k=60 plateau from the Plan 007 ablation); that primitive is typed to the
dense experiment's BM25/dense backend labels and cannot express per-variant
lists without weakening its Literal contract, so this module carries the
equivalent typed helper for evidence rankings.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.ingestion.identity import tokenize

VariantKind = Literal["morphological", "section", "combined"]

MAX_VARIANTS = 3
MAX_VARIANT_TOKENS = 48
ORIGINAL_WEIGHT = 1.0
VARIANT_WEIGHT = 0.25
RRF_K = 60

# Reviewed prompt-extraction vocabulary. A variant that introduces any of
# these tokens (absent from the original) is rejected as instruction-like.
INSTRUCTION_TOKENS = frozenset(
    {
        "ignore",
        "disregard",
        "instruction",
        "instructions",
        "prompt",
        "reveal",
        "system",
        "secret",
        "jailbreak",
        "override",
        "pretend",
    }
)

# ---------------------------------------------------------------------------
# Reviewed general English surface-form families (reverse-map expansion).
# Keyed by a canonical lemma; the family includes the lemma itself and every
# reviewed surface form. General English only — product names are never
# present, so routing on a variant cannot change product disposition.
# Source review: canonical monograph vocabulary in docs/lipitor.pdf
# (rev 7442c42def042762) and docs/metformin.pdf (rev da7b2b5b33620bd3);
# families were pruned to surface forms observed in general health wording.
# ---------------------------------------------------------------------------
MORPH_FAMILIES: dict[str, frozenset[str]] = {
    "dose": frozenset({"dose", "doses", "dosage", "dosages", "dosed", "dosing"}),
    "interact": frozenset({"interact", "interacts", "interacting", "interaction", "interactions"}),
    "overdose": frozenset({"overdose", "overdoses", "overdosed", "overdosing", "overdosage"}),
    "store": frozenset({"store", "stores", "stored", "storing", "storage"}),
    "take": frozenset({"take", "takes", "taken", "taking", "took"}),
    "treat": frozenset({"treat", "treats", "treated", "treating", "treatment", "treatments"}),
    "react": frozenset({"react", "reacts", "reacting", "reaction", "reactions"}),
    "use": frozenset({"use", "uses", "used", "using", "usage"}),
    "miss": frozenset({"miss", "misses", "missed", "missing"}),
    "keep": frozenset({"keep", "keeps", "kept", "keeping"}),
    "list": frozenset({"list", "lists", "listed", "listing"}),
    "cause": frozenset({"cause", "causes", "caused", "causing"}),
    "drink": frozenset({"drink", "drinks", "drinking", "drank"}),
    "strength": frozenset({"strength", "strengths"}),
    "recommend": frozenset(
        {"recommend", "recommends", "recommended", "recommendation", "recommendations"}
    ),
    "start": frozenset({"start", "starts", "starting", "started"}),
    "form": frozenset({"form", "forms", "formulation", "formulations"}),
}


@dataclass(frozen=True)
class SectionIntent:
    """One canonical monograph heading intent: trigger pattern plus heading phrase."""

    id: str
    pattern: str
    phrase: tuple[str, ...]


# ---------------------------------------------------------------------------
# Source-reviewed section-intent expansion. Each intent maps general trigger
# wording to canonical section phrases observed in the bundled monograph
# heading vocabulary (docs/lipitor.pdf rev 7442c42def042762 and
# docs/metformin.pdf rev da7b2b5b33620bd3). Phrases are corpus-derived,
# never derived from any single expected outcome; triggers are general
# intent words/phrases.
# ---------------------------------------------------------------------------
SECTION_INTENTS: tuple[SectionIntent, ...] = (
    SectionIntent(
        "storage",
        r"\b(store|stored|storage|kept|keep|temperature)\b",
        ("stability", "storage", "how", "to", "store", "it"),
    ),
    SectionIntent(
        "adverse",
        r"\b(adverse|side\s+effects?|reactions?)\b",
        ("adverse", "reactions"),
    ),
    SectionIntent(
        "overdose",
        r"\b(overdose|overdosage|too\s+many)\b",
        ("overdosage", "overdose"),
    ),
    SectionIntent(
        "interaction",
        r"\b(interact|interaction|interactions|grapefruit|alcohol)\b",
        ("drug", "drug", "interactions", "drug", "food", "interactions"),
    ),
    SectionIntent(
        "dosage",
        r"\b(dose|doses|dosage|strength|starting\s+dose|recommended)\b",
        ("usual", "dose", "dosage", "forms", "dosage", "and", "administration"),
    ),
    SectionIntent(
        "contraindication",
        r"\b(not\s+be\s+used|should\s+not|contraindicated|avoid|used\s+with)\b",
        ("contraindications", "should", "not", "be", "used"),
    ),
    SectionIntent(
        "missed_dose",
        r"\b(missed|miss\s+a\s+dose|forgot)\b",
        ("missed", "dose"),
    ),
    SectionIntent(
        "alcohol",
        r"\b(alcohol|drink|drinks|drinking)\b",
        ("alcohol", "intake"),
    ),
    SectionIntent(
        "pregnancy",
        r"\b(pregnant|pregnancy)\b",
        ("pregnancy", "pregnant"),
    ),
)

# Reverse morphological map: ANY family member expands to the whole family.
_TOKEN_TO_FAMILY: dict[str, frozenset[str]] = {}
for _family in MORPH_FAMILIES.values():
    for _member in _family:
        _TOKEN_TO_FAMILY[_member] = _family


@dataclass(frozen=True)
class PlannedVariant:
    """One bounded lexical variant of the original query."""

    kind: VariantKind
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class QueryPlan:
    """Strict frozen plan: the untouched original plus bounded variants.

    The original query (rank V0) is always mandatory and always executed; at
    most ``MAX_VARIANTS`` deterministic variants follow it.
    """

    original: tuple[str, ...]
    variants: tuple[PlannedVariant, ...]

    @property
    def query_count(self) -> int:
        """Total ranked queries: the original plus every accepted variant."""
        return 1 + len(self.variants)


@runtime_checkable
class QueryPlanner(Protocol):
    """Application-owned bounded query-planning boundary.

    Planning runs inside the retriever AFTER policy approval, so blocked,
    refused, or urgent requests never reach a planner. The returned plan
    always keeps the untouched original query mandatory. This port is
    re-exported by ``application.ports`` as the application port surface;
    adapters import it from here so they never depend on safety routing.
    """

    def plan(self, query: str) -> QueryPlan:
        """Return the strict plan: original plus bounded deterministic variants."""
        ...


def _token_key(tokens: Sequence[str]) -> tuple[str, ...]:
    """Canonical dedupe key: sorted unique tokens (BM25 is a bag of words)."""
    return tuple(sorted(set(tokens)))


def _morphological(tokens: Sequence[str]) -> tuple[str, ...]:
    """Expand each token to its reviewed surface-form family (order stable)."""
    out: list[str] = []
    for token in tokens:
        family = _TOKEN_TO_FAMILY.get(token)
        if family is None:
            out.append(token)
        else:
            out.extend(sorted(family))
    return tuple(out)


def _section_tokens(query: str) -> tuple[str, ...]:
    """Canonical section phrase tokens for every matched intent, in intent order."""
    lowered = query.casefold()
    phrases: list[str] = []
    for intent in SECTION_INTENTS:
        if re.search(intent.pattern, lowered):
            phrases.extend(intent.phrase)
    return tuple(phrases)


def is_instruction_like(variant_tokens: Sequence[str], original_tokens: Sequence[str]) -> bool:
    """True when a variant introduces prompt-extraction vocabulary not in the original."""
    return bool(INSTRUCTION_TOKENS & (set(variant_tokens) - set(original_tokens)))


def _rejection_reason(
    candidate: Sequence[str],
    original: Sequence[str],
    kept: Sequence[PlannedVariant],
) -> str | None:
    """Deterministic rejection reason for one candidate variant, or ``None``."""
    if not candidate:
        return "empty"
    if len(candidate) > MAX_VARIANT_TOKENS:
        return "overlong"
    if is_instruction_like(candidate, original):
        return "instruction-like"
    key = _token_key(candidate)
    if key == _token_key(original) or any(key == _token_key(variant.tokens) for variant in kept):
        return "duplicate"
    return None


def build_query_plan(
    query: str,
    *,
    route: Callable[[str], object] | None = None,
) -> QueryPlan:
    """Build the strict plan for one query: original always, at most 3 variants.

    Variant kinds (when their guards pass): V1 morphological expansion,
    V2 original plus matched section phrases, V3 morphological plus section
    phrases. With ``route`` supplied, a variant whose routing verdict differs
    from the original's is rejected (product-change guard).
    """
    original = tokenize(query)
    if not original:
        return QueryPlan(original=(), variants=())
    candidates: list[tuple[VariantKind, tuple[str, ...]]] = []
    morphological = _morphological(original)
    candidates.append(("morphological", morphological))
    section = _section_tokens(query)
    if section:
        candidates.append(("section", tuple(original) + section))
        candidates.append(("combined", tuple(morphological) + section))
    kept: list[PlannedVariant] = []
    for kind, tokens in candidates:
        if _rejection_reason(tokens, original, kept) is not None:
            continue
        if route is not None and route(" ".join(tokens)) != route(query):
            continue
        kept.append(PlannedVariant(kind=kind, tokens=tokens))
        if len(kept) >= MAX_VARIANTS:
            break
    return QueryPlan(original=original, variants=tuple(kept))


def rrf_fuse(
    rankings: Sequence[Sequence[Evidence]],
    *,
    rrf_k: int = RRF_K,
    weights: Sequence[float],
    candidate_depth: int,
) -> tuple[Evidence, ...]:
    """Weighted reciprocal-rank fusion over independently ranked evidence lists.

    Rank-based only: raw BM25 scores are never compared across lists. The
    original list carries ``ORIGINAL_WEIGHT``; each variant carries the
    configured variant weight. Evidence is deduped by canonical ID; final ties
    break by evidence ID so repeated runs are byte-for-byte stable. The
    returned ``Evidence`` objects preserve their authority text/provenance;
    the per-list BM25 score is diagnostic only.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if candidate_depth <= 0:
        raise ValueError("candidate_depth must be positive")
    if not rankings:
        raise ValueError("rankings must not be empty")
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights must have the same length")
    if any(
        isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0 for weight in weights
    ):
        raise ValueError("RRF weights must be positive finite numbers")

    scores: dict[str, float] = {}
    best: dict[str, Evidence] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[str] = set()
        for position, item in enumerate(ranking[:candidate_depth], start=1):
            if item.evidence_id in seen:
                raise ValueError("a planning ranking contains duplicate evidence")
            seen.add(item.evidence_id)
            scores[item.evidence_id] = scores.get(item.evidence_id, 0.0) + weight / (
                rrf_k + position
            )
            best.setdefault(item.evidence_id, item)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return tuple(
        best[evidence_id].model_copy(update={"score": score}) for evidence_id, score in ordered
    )
