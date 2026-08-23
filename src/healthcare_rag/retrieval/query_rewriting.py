"""Bounded structured query rewriting contract.

``QueryRewrite`` is one bounded rewrite of the original query: the untouched
original itself (``kind="original"``) or a model-produced expansion
(``kind="expansion"``). Rewrites are untrusted model output, so the value
fails closed at construction: text is bounded, tokens must equal the shared
lexical tokenizer's output for that text, and the token budget reuses the
reviewed bounded-query cap of the lexical planner
(``retrieval/query_planning.MAX_VARIANT_TOKENS``) so no second, unreviewed
bound exists.

``StructuredQueryRewrite`` is the full typed rewrite of one query: the
mandatory untouched ``original`` plus bounded lexical/semantic query
channels, canonical monograph ``section_hints``, ``must_include_terms``, a
``RewriteReason`` explanation code, and the pinned schema ``rewrite_version``.
It is the F008 structured-semantic-rewrite contract (decisions/04 and
architecture/05): construction removes bag-of-words duplicates and rejects
output that changes the product, introduces personal data, dosage/treatment
advice, or instruction-like content, drops the source frame, or exceeds the
bounded budgets — so a provider can never smuggle authority-changing wording
past the boundary. The ``original`` field is always present and is the
highest-weighted query by construction; the deterministic planner remains the
mandatory fallback and ablation leg.

``RewriterConfig`` is the validated, fingerprinted configuration contract of
the optional semantic rewriter. (The seed port placed it in
``retrieval/profiles.py``; F008 re-homes it here because ``profiles.py`` is
outside the F008 exclusive path lock. The retrieval profile vocabulary
itself is unchanged.) Every limit is validated against the reviewed caps
declared in this module so a config can never widen an unreviewed bound.

``QueryRewriter`` is the internal protocol below the application ports that
produces per-channel rewrites: the untouched original is always the first
rewrite, and a rewrite can never change product routing or safety semantics —
it is only an expansion of surface wording, and the deterministic policy has
already run on the original before the rewriter is ever invoked.
``SemanticQueryRewriter`` is the structured-rewrite protocol the optional
provider adapter and its deterministic fallback implement.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, ValidationInfo, field_validator, model_validator

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.profiles import profile_fingerprint
from healthcare_rag.retrieval.query_planning import (
    INSTRUCTION_TOKENS,
    MAX_VARIANT_TOKENS,
)

QueryRewriteKind = Literal["original", "expansion"]

MAX_REWRITE_TEXT = 500

# ---------------------------------------------------------------------------
# Structured rewrite contract versions and channel budgets. Every budget is
# shared vocabulary with the deterministic planner (MAX_VARIANT_TOKENS) or a
# reviewed cap introduced here; the provider prompt names the same budgets,
# and the RewriterConfig validates its limits against these caps so a config
# can never widen an unreviewed bound.
# ---------------------------------------------------------------------------
REWRITE_SCHEMA_VERSION = "1"
REWRITE_VALIDATION_VERSION = "1"

MAX_LEXICAL_QUERIES = 3
MAX_SEMANTIC_QUERIES = 3
MAX_SECTION_HINTS = 4
MAX_MUST_INCLUDE_TERMS = 8
MAX_MUST_INCLUDE_TOKENS = 8
MAX_ORIGINAL_TEXT = 10_000

RewriteReason = Literal[
    "original",
    "synonym_expansion",
    "mechanism",
    "interaction",
    "dosage_formulation",
    "section",
    "source_framed",
    "generic",
]


class QueryRewrite(StrictModel):
    """One bounded rewrite of the original query.

    ``text`` is the rewrite's query string (bounded) and ``tokens`` is its
    shared-lexical tokenization, validated to be exactly
    ``tokenize(text)`` so a rewrite can never carry tokens its text does not
    contain. The token budget is the reviewed bounded-query cap shared with
    the lexical planner; a rewrite that exceeds it is rejected.
    """

    kind: QueryRewriteKind
    text: str = Field(min_length=1, max_length=MAX_REWRITE_TEXT)
    tokens: tuple[str, ...] = Field(min_length=1, max_length=MAX_VARIANT_TOKENS)

    @field_validator("tokens")
    @classmethod
    def _tokens_match_text(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        """Reject a rewrite whose tokens are not its text's tokenization."""
        text = info.data.get("text")
        if text is not None and value != tokenize(text):
            raise ValueError("tokens must equal the shared tokenization of text")
        return value


@runtime_checkable
class QueryRewriter(Protocol):
    """Internal structured-query-rewriting boundary (below the application ports).

    The rewriter is invoked only after the deterministic policy has approved
    the untouched original, so blocked, refused, and urgent requests never
    reach it. The returned tuple always starts with the untouched original as
    its first rewrite (``kind="original"``); every following rewrite is a
    bounded expansion that preserves product routing and safety semantics by
    construction. Rewrites are untrusted model output: the retrieval stage
    treats them as candidates, never as authority.
    """

    async def rewrite(self, query: str) -> tuple[QueryRewrite, ...]:
        """Return the original rewrite plus bounded, semantics-preserving expansions."""
        ...


# ---------------------------------------------------------------------------
# Reviewed rejection vocabularies. Product aliases map the two bundled
# monograph products to their reviewed surface names (Lipitor/atorvastatin;
# metformin/Glucophage) so a rewrite may paraphrase the SAME product but can
# never introduce a different product name. Personal-reference and
# dosage-unit vocabularies reject advice/instruction-shaped output; the
# instruction vocabulary is shared with the deterministic planner. The
# source-frame vocabulary names document-referential wording (monograph,
# label, according, states/says/stated, product) and deliberately excludes
# weaker tokens like "information", which appear in ordinary non-framed
# queries and would over-reject.
# ---------------------------------------------------------------------------
PRODUCT_TOKEN_ALIASES: dict[str, frozenset[str]] = {
    "lipitor": frozenset({"lipitor", "atorvastatin"}),
    "atorvastatin": frozenset({"lipitor", "atorvastatin"}),
    "metformin": frozenset({"metformin", "glucophage"}),
    "glucophage": frozenset({"metformin", "glucophage"}),
}
PRODUCT_TOKENS: frozenset[str] = frozenset().union(*PRODUCT_TOKEN_ALIASES.values())

PERSONAL_TOKENS: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "mine",
        "myself",
        "we",
        "us",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

SOURCE_FRAME_TOKENS: frozenset[str] = frozenset(
    {"monograph", "label", "according", "states", "says", "stated", "product"}
)

_DOSAGE_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|tablets?|capsules?)\b")
_IMPERATIVE_VERBS: frozenset[str] = frozenset(
    {
        "take",
        "start",
        "increase",
        "decrease",
        "reduce",
        "switch",
        "stop",
        "try",
        "use",
        "add",
        "double",
    }
)
_DOSAGE_TOPIC_TOKENS: frozenset[str] = frozenset(
    {
        "dose",
        "doses",
        "dosage",
        "dosages",
        "mg",
        "mcg",
        "tablet",
        "tablets",
        "capsule",
        "capsules",
        "medication",
        "medicine",
    }
)

_CHANNEL_CAPS: dict[str, int] = {
    "lexical_queries": MAX_LEXICAL_QUERIES,
    "semantic_queries": MAX_SEMANTIC_QUERIES,
    "section_hints": MAX_SECTION_HINTS,
    "must_include_terms": MAX_MUST_INCLUDE_TERMS,
}


def _token_key(tokens: Iterable[str]) -> tuple[str, ...]:
    """Canonical dedupe key: sorted unique tokens (BM25 is a bag of words)."""
    return tuple(sorted(set(tokens)))


def _bag_key(text: str) -> tuple[str, ...]:
    """Bag-of-words key of one query string (empty string keys to ``()``)."""
    return _token_key(tokenize(text))


def _product_closure(tokens: frozenset[str]) -> frozenset[str]:
    """Reviewed product-name closure: every token plus its product aliases."""
    closed: set[str] = set()
    for token in tokens:
        closed.update(PRODUCT_TOKEN_ALIASES.get(token, frozenset({token})))
    return frozenset(closed)


def _entry_rejection_reason(
    entry: str,
    *,
    original_tokens: frozenset[str],
    frame_tokens: frozenset[str],
    frame_required: bool,
    seen_keys: set[tuple[str, ...]],
) -> str | None:
    """First rejection reason for one channel entry, or ``None``.

    ``frame_required`` applies the source-frame rule to the query-shaped
    channels only (lexical/semantic); section hints and must-include terms
    are corpus-vocabulary anchors, not query restatements, and are exempt.
    """
    tokens = tokenize(entry)
    if not tokens:
        return "empty"
    if len(entry) > MAX_REWRITE_TEXT or len(tokens) > MAX_VARIANT_TOKENS:
        return "overlong"
    key = _token_key(tokens)
    if key in seen_keys:
        return "duplicate"
    new = frozenset(tokens) - original_tokens
    if new & INSTRUCTION_TOKENS:
        return "instruction-like"
    products = frozenset(tokens) & PRODUCT_TOKENS
    if products and not products <= _product_closure(original_tokens & PRODUCT_TOKENS):
        return "product-change"
    if new & PERSONAL_TOKENS:
        return "personal-reference"
    lowered = entry.casefold()
    if _DOSAGE_UNIT_RE.search(lowered) or (
        tokens[0] in _IMPERATIVE_VERBS and frozenset(tokens) & _DOSAGE_TOPIC_TOKENS
    ):
        return "dosage-advice"
    if frame_required and frame_tokens and not (frozenset(tokens) & frame_tokens):
        return "source-frame-change"
    return None


def rewrite_rejection_reason(
    original: str,
    *,
    lexical_queries: Sequence[str] = (),
    semantic_queries: Sequence[str] = (),
    section_hints: Sequence[str] = (),
    must_include_terms: Sequence[str] = (),
) -> str | None:
    """First rejection reason across every channel, or ``None`` when acceptable.

    Channels are inspected in canonical order: lexical, semantic, section
    hints, must-include terms. Duplicate entries (bag-of-words equal to the
    original or an earlier entry) are reported as ``duplicate`` — the
    structured model removes them, diagnostics report them. The source-frame
    rule applies only to the query-shaped channels. This function never
    raises: diagnostics and the model validator share it.
    """
    original_tokens = frozenset(tokenize(original))
    if not original_tokens:
        return "empty-original"
    frame_tokens = original_tokens & SOURCE_FRAME_TOKENS
    seen: set[tuple[str, ...]] = {_token_key(original_tokens)}
    for entry in (*lexical_queries, *semantic_queries):
        reason = _entry_rejection_reason(
            entry,
            original_tokens=original_tokens,
            frame_tokens=frame_tokens,
            frame_required=True,
            seen_keys=seen,
        )
        if reason is not None:
            return reason
        seen.add(_bag_key(entry))
    for entry in (*section_hints, *must_include_terms):
        reason = _entry_rejection_reason(
            entry,
            original_tokens=original_tokens,
            frame_tokens=frame_tokens,
            frame_required=False,
            seen_keys=seen,
        )
        if reason is not None:
            return reason
        seen.add(_bag_key(entry))
    return None


def dedupe_rewrite_channels(
    original: str,
    *,
    lexical_queries: Sequence[str],
    semantic_queries: Sequence[str],
    section_hints: Sequence[str],
    must_include_terms: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Remove bag-of-words duplicates across the four channels, order-stable.

    First occurrence wins in canonical channel order (lexical, semantic,
    hints, terms); an entry equivalent to the original is removed. Used by
    the deterministic rewriter so its fallback output is normalized before
    construction.
    """
    seen: set[tuple[str, ...]] = {_bag_key(original)}
    kept: list[tuple[str, ...]] = []
    for channel in (lexical_queries, semantic_queries, section_hints, must_include_terms):
        entries: list[str] = []
        for entry in channel:
            key = _bag_key(entry)
            if key in seen:
                continue
            seen.add(key)
            entries.append(entry)
        kept.append(tuple(entries))
    return (kept[0], kept[1], kept[2], kept[3])


class StructuredQueryRewrite(StrictModel):
    """The full typed, bounded rewrite of one approved query.

    ``original`` is mandatory and untouched — it is always the highest-weight
    retrieval query. Every channel is bounded (entry counts and token counts),
    and construction removes bag-of-words duplicates and rejects
    product-changing, personal, dosage-advice, instruction-like, and
    source-frame-dropping output (see :func:`rewrite_rejection_reason`), so
    untrusted provider output fails closed at the trust boundary.
    ``explanation_code`` is the reviewed reason vocabulary and
    ``rewrite_version`` must match :data:`REWRITE_SCHEMA_VERSION` (fail closed
    on schema drift).
    """

    original: str = Field(min_length=1, max_length=MAX_ORIGINAL_TEXT)
    lexical_queries: tuple[str, ...] = ()
    semantic_queries: tuple[str, ...] = ()
    section_hints: tuple[str, ...] = ()
    must_include_terms: tuple[str, ...] = ()
    explanation_code: RewriteReason
    rewrite_version: str = Field(min_length=1)

    @field_validator("original")
    @classmethod
    def _original_non_blank(cls, value: str) -> str:
        """Reject blank originals before any channel rule runs."""
        if not value.strip():
            raise ValueError("original must be a non-empty query")
        return value

    @field_validator(
        "lexical_queries",
        "semantic_queries",
        "section_hints",
        "must_include_terms",
        mode="before",
    )
    @classmethod
    def _parse_lists(cls, value: object) -> object:
        """Coerce JSON lists to strict tuples at the trust boundary."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("lexical_queries", "semantic_queries", "section_hints")
    @classmethod
    def _validate_query_channels(
        cls, value: tuple[str, ...], info: ValidationInfo
    ) -> tuple[str, ...]:
        """Bound query-shaped channel entries (shared lexical token budget)."""
        return _validate_channel_entries(value, info, max_tokens=MAX_VARIANT_TOKENS)

    @field_validator("must_include_terms")
    @classmethod
    def _validate_terms(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        """Bound must-include terms to short, searchable phrases."""
        return _validate_channel_entries(value, info, max_tokens=MAX_MUST_INCLUDE_TOKENS)

    @model_validator(mode="before")
    @classmethod
    def _normalize_inputs(cls, data: object) -> object:
        """Remove bag-of-words duplicates before field validation.

        The reviewed invariant says duplicates are removed, not rejected, and
        normalizing the raw input (rather than returning a modified model)
        makes the behavior identical for ``__init__`` and ``model_validate``
        construction paths. Structural problems are left to field validation.
        """
        if not isinstance(data, dict):
            return data
        original = data.get("original")
        if not isinstance(original, str):
            return data
        channels = [
            data.get(field, ())
            for field in (
                "lexical_queries",
                "semantic_queries",
                "section_hints",
                "must_include_terms",
            )
        ]
        if not all(isinstance(channel, (list, tuple)) for channel in channels):
            return data
        if not all(isinstance(entry, str) for channel in channels for entry in channel):
            return data  # malformed entries surface as field validation errors
        lexical, semantic, hints, terms = dedupe_rewrite_channels(
            original,
            lexical_queries=channels[0],
            semantic_queries=channels[1],
            section_hints=channels[2],
            must_include_terms=channels[3],
        )
        normalized = dict(data)
        normalized["lexical_queries"] = lexical
        normalized["semantic_queries"] = semantic
        normalized["section_hints"] = hints
        normalized["must_include_terms"] = terms
        return normalized

    @model_validator(mode="after")
    def _pin_version_and_reject(self) -> StructuredQueryRewrite:
        """Pin the schema version and reject unsafe output.

        Every semantic rule failure rejects the whole rewrite so no partial,
        unsafe variant can survive; duplicates were already removed by the
        before-validator.
        """
        if self.rewrite_version != REWRITE_SCHEMA_VERSION:
            raise ValueError("rewrite schema version mismatch")
        reason = rewrite_rejection_reason(
            self.original,
            lexical_queries=self.lexical_queries,
            semantic_queries=self.semantic_queries,
            section_hints=self.section_hints,
            must_include_terms=self.must_include_terms,
        )
        if reason is not None:
            raise ValueError(f"rewrite rejected: {reason}")
        return self

    @property
    def query_count(self) -> int:
        """Total retrievable queries: the original plus every channel entry."""
        return (
            1
            + len(self.lexical_queries)
            + len(self.semantic_queries)
            + len(self.section_hints)
            + len(self.must_include_terms)
        )


def _validate_channel_entries(
    value: tuple[str, ...],
    info: ValidationInfo,
    *,
    max_tokens: int,
) -> tuple[str, ...]:
    """Bound one channel: entry count cap, non-blank entries, token/text caps."""
    field = info.field_name or "channel"
    cap = _CHANNEL_CAPS[field]
    if len(value) > cap:
        raise ValueError(f"{field} exceeds the {cap}-entry bound")
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{field} entries must be non-empty strings")
        if len(entry) > MAX_REWRITE_TEXT:
            raise ValueError(f"{field} entries exceed the text bound")
        tokens = tokenize(entry)
        if not tokens or len(tokens) > max_tokens:
            raise ValueError(f"{field} entries exceed the {max_tokens}-token bound")
    return value


@runtime_checkable
class SemanticQueryRewriter(Protocol):
    """Structured semantic-rewrite boundary below the application ports.

    Implemented by the optional provider adapter and by the deterministic
    fallback; invoked only after policy approval and product routing on the
    untouched original, so blocked, refused, and urgent requests never reach
    a rewriter. The returned rewrite always carries the untouched original
    (highest weight) and never changes product routing or safety semantics.
    Provider faults are the adapter's responsibility and never escape this
    boundary — the deterministic fallback absorbs them.
    """

    async def rewrite(
        self,
        query: str,
        *,
        products: tuple[Product, ...] = (),
    ) -> StructuredQueryRewrite:
        """Return the validated structured rewrite (original always present)."""
        ...


RewriterProvider = Literal["none", "openai"]


class RewriterConfig(StrictModel):
    """Configuration contract for the optional semantic query rewriter.

    The structured rewriter is an opt-in, settings-gated provider path: the
    default runtime selects the deterministic fallback only, and the factory
    never links a provider SDK unless the provider is selected and the SDK is
    linked in the build (see ``adapters/retrieval/query_rewriter`` — in the
    F008 state the provider channel is configured-not-runnable because the
    SDK import is confined out of the build by Import Linter). Every limit is
    validated against the reviewed caps of the rewrite schema (declared in
    this module) so a config can never widen an unreviewed bound, and the
    ``fingerprint`` digests every material option (provider, model,
    temperature, timeout, channel limits, prompt/schema/validation versions)
    so any reviewed change is visible without re-deriving it. The
    adapter-level reproducibility identity additionally covers the prompt
    bytes and the schema/validation versions (see
    ``adapters/retrieval/query_rewriter.rewriter_fingerprint``).

    Relocated from ``retrieval/profiles.py`` (the P006 seed location) because
    the F008 exclusive path lock does not include ``profiles.py``; the
    retrieval profile vocabulary itself is untouched.
    """

    schema_version: Literal[1] = 1
    kind: Literal["rewriter-config-v1"] = "rewriter-config-v1"
    enabled: bool = True
    provider: RewriterProvider = "none"
    model: str = Field(default="gpt-4o-mini", min_length=1)
    temperature: float = Field(default=0.0, ge=0, le=1)
    timeout_seconds: float = Field(default=10.0, gt=0)
    max_lexical_queries: int = Field(default=MAX_LEXICAL_QUERIES, ge=0, le=MAX_LEXICAL_QUERIES)
    max_semantic_queries: int = Field(default=MAX_SEMANTIC_QUERIES, ge=0, le=MAX_SEMANTIC_QUERIES)
    max_section_hints: int = Field(default=MAX_SECTION_HINTS, ge=0, le=MAX_SECTION_HINTS)
    max_must_include_terms: int = Field(
        default=MAX_MUST_INCLUDE_TERMS, ge=0, le=MAX_MUST_INCLUDE_TERMS
    )
    max_query_tokens: int = Field(default=MAX_VARIANT_TOKENS, ge=1, le=MAX_VARIANT_TOKENS)
    prompt_version: str = Field(default="1", min_length=1)
    rewrite_schema_version: str = Field(default=REWRITE_SCHEMA_VERSION, min_length=1)
    validation_version: str = Field(default=REWRITE_VALIDATION_VERSION, min_length=1)

    @field_validator("temperature", "timeout_seconds")
    @classmethod
    def _finite_settings(cls, value: float) -> float:
        """Reject non-finite provider settings before they reach the adapter."""
        if not math.isfinite(value):
            raise ValueError("rewriter settings must be finite")
        return value

    @model_validator(mode="after")
    def _pin_schema_versions(self) -> RewriterConfig:
        """Fail closed on schema/validation version drift at construction."""
        if self.rewrite_schema_version != REWRITE_SCHEMA_VERSION:
            raise ValueError("rewrite_schema_version must match the reviewed schema version")
        if self.validation_version != REWRITE_VALIDATION_VERSION:
            raise ValueError("validation_version must match the reviewed validation version")
        return self

    @property
    def fingerprint_inputs(self) -> dict[str, object]:
        """Every material setting of this config in canonical form."""
        return self.model_dump(mode="json")

    @property
    def fingerprint(self) -> str:
        """Hash every material setting of this config."""
        return profile_fingerprint(self.fingerprint_inputs)
