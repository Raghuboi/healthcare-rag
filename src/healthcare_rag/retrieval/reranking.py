"""Pure bounded reranking contracts: identity preservation and the client boundary.

A reranker receives a bounded tuple of existing candidates plus one finite
score per bounded candidate and must return every input ID exactly once — no
invented IDs, no dropped IDs, finite scores, deterministic evidence-ID tie
breaks, and the unranked tail preserved in order. :func:`apply_rerank_scores`
enforces all of that in pure Python, so an SDK adapter can never corrupt
candidate identity.

``RerankScore`` carries one bounded-input candidate and its finite raw
reranker score; ``apply_rerank_scores`` applies the scores to a bounded
prefix of the candidates and writes the sigmoid-bounded ``[0, 1]`` diagnostic
score back to ``Evidence.score``.

``RerankClient`` is the raw provider-client boundary (one finite score per
input text, in order); the reranking stage pairs those scores with candidate
identities — the client's pairing is never trusted. The stage itself is the
concrete composition of :func:`apply_rerank_scores` over a client:
:class:`RerankStage` wraps an inner retriever, applies query-local score
normalization (:func:`normalize_rerank_scores`), a position-aware blend with
the fused order (:func:`blend_rerank_scores`), top-rank protection
(:func:`enforce_top_rank_protection` — an exact high-confidence top hit is
never demoted below the citation floor), and bounded evidence diversity
(:mod:`healthcare_rag.retrieval.diversity`) before returning the final
bounded evidence list. Provider faults propagate (the stage never silently
falls back to the un-reranked list), and the stage exposes its identity
trace through :meth:`RerankStage.rerank_observation` so evaluation harnesses
can verify that the rerank step preserved every candidate ID exactly once.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import EVIDENCE_ID_MAX, EVIDENCE_ID_MIN
from healthcare_rag.retrieval.diversity import select_diverse

#: Pinned reranker identity served by the compose stack (docker-compose.yml
#: ``reranker-service``; TEI cross-encoder). The revision is the immutable
#: HF revision the service pins; the profile references this identity so the
#: rerank stage is reproducible.
RERANKER_MODEL_ID = "Alibaba-NLP/gte-multilingual-reranker-base"
RERANKER_MODEL_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"

#: Significant query tokens are alphabetic runs of at least this many
#: characters; shorter tokens (articles, prepositions) never count toward an
#: exact-hit determination.
_MIN_SIGNIFICANT_TOKEN = 3

_TOKEN = re.compile(r"[a-z0-9]+")


class RerankScore(StrictModel):
    """One bounded-input candidate and its finite raw reranker score.

    ``source_rank`` is the candidate's 1-based position in the bounded input
    the reranker received; ``raw_score`` is the reranker's native logit and
    must be finite. Identity (``evidence_id``) and rank are validated against
    the bounded input by :func:`apply_rerank_scores`, never trusted on their
    own.
    """

    evidence_id: str = Field(min_length=EVIDENCE_ID_MIN, max_length=EVIDENCE_ID_MAX)
    source_rank: int = Field(ge=1)
    raw_score: float

    @field_validator("raw_score")
    @classmethod
    def _finite_raw_score(cls, value: float) -> float:
        """Reject non-finite reranker logits before they reach any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("raw_score must be finite")
        return value


def _sigmoid(value: float) -> float:
    """Map a finite logit to a bounded diagnostic score without overflow."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def apply_rerank_scores(
    candidates: tuple[Evidence, ...],
    scores: tuple[RerankScore, ...],
    *,
    rerank_depth: int,
) -> tuple[Evidence, ...]:
    """Apply scores to a bounded prefix while preserving every candidate ID.

    Only the first ``rerank_depth`` candidates are reranked; the tail keeps
    its input order. The score set must contain exactly the bounded prefix's
    evidence IDs — duplicates, invented IDs, dropped IDs, and source-rank
    drift fail closed — and ties break by evidence ID, so repeated runs are
    byte-for-byte stable. The reranked prefix is returned with
    ``Evidence.score`` set to the sigmoid-bounded diagnostic of its raw
    score; a final identity check guarantees the output set equals the input
    set.
    """
    if rerank_depth <= 0:
        raise ValueError("rerank_depth must be positive")
    if not candidates:
        if scores:
            raise ValueError("reranker invented candidates for an empty input")
        return ()
    candidate_ids = [item.evidence_id for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate list contains duplicate evidence IDs")
    bounded = candidates[:rerank_depth]
    expected_ids = {item.evidence_id for item in bounded}
    score_ids = [item.evidence_id for item in scores]
    if len(score_ids) != len(set(score_ids)):
        raise ValueError("reranker returned duplicate evidence IDs")
    if set(score_ids) != expected_ids or len(scores) != len(bounded):
        raise ValueError("reranker introduced or dropped candidate IDs")
    if sorted(item.source_rank for item in scores) != list(range(1, len(bounded) + 1)):
        raise ValueError("reranker source ranks do not match the bounded input")
    by_id = {item.evidence_id: item for item in bounded}
    ordered = sorted(scores, key=lambda item: (-item.raw_score, item.evidence_id))
    reranked = tuple(
        by_id[item.evidence_id].model_copy(update={"score": _sigmoid(item.raw_score)})
        for item in ordered
    )
    output = reranked + candidates[len(bounded) :]
    if {item.evidence_id for item in output} != set(candidate_ids) or len(output) != len(
        candidates
    ):
        raise ValueError("reranking failed candidate identity preservation")
    return output


def normalize_rerank_scores(scores: Sequence[float]) -> tuple[float, ...]:
    """Map a query-local score set to ``[0, 1]`` without reordering anything.

    Min-max scaling is monotone non-decreasing, so it preserves the reranker's
    raw ordering, every tie, and therefore the source/fused/original ranks the
    scores were paired with; the only reordering decision is made explicitly
    by :func:`blend_rerank_scores`. A degenerate set (all equal) maps to
    ``0.5`` for every score so no candidate is favored by arithmetic.
    Non-finite scores fail closed before any arithmetic.
    """
    if not scores:
        return ()
    values = [float(value) for value in scores]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("normalization requires finite reranker scores")
    low, high = min(values), max(values)
    if high == low:
        return tuple(0.5 for _ in values)
    return tuple((value - low) / (high - low) for value in values)


def position_prior(source_rank: int, depth: int) -> float:
    """Linear position prior over the bounded input: rank 1 gets 1.0, the last rank gets ``1/depth``.

    The prior is the position-aware half of the blend: it keeps the fused
    order (the pre-rerank ``source_rank``) influential without letting it
    dominate the learned scores. ``depth`` must be positive and
    ``source_rank`` within ``[1, depth]``.
    """
    if depth <= 0:
        raise ValueError("depth must be positive")
    if not 1 <= source_rank <= depth:
        raise ValueError("source_rank must be within [1, depth]")
    return 1.0 - (source_rank - 1) / depth


def blend_rerank_scores(
    *,
    normalized_rerank: Sequence[float],
    source_rank: Sequence[int],
    blend_weight: float,
    depth: int,
) -> tuple[float, ...]:
    """Blend normalized learned scores with the fused order position prior.

    ``blend = blend_weight * normalized_rerank + (1 - blend_weight) * prior``.
    Every output is finite and bounded by ``[0, 1]``; equal inputs give equal
    outputs, so deterministic evidence-ID tie breaks downstream still apply
    to exact ties only. All sequences must share one length and ``depth``
    must match the bounded input size.
    """
    if not 0 <= blend_weight <= 1 or not math.isfinite(blend_weight):
        raise ValueError("blend_weight must be a finite value in [0, 1]")
    if depth <= 0:
        raise ValueError("depth must be positive")
    normalized = [float(value) for value in normalized_rerank]
    ranks = [int(value) for value in source_rank]
    if len(normalized) != len(ranks) or len(normalized) != depth:
        raise ValueError("normalized scores, source ranks, and depth must agree")
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError("blend requires finite normalized scores")
    if any(not 1 <= rank <= depth for rank in ranks):
        raise ValueError("source ranks must be within [1, depth]")
    blended: list[float] = []
    for score, rank in zip(normalized, ranks, strict=True):
        prior = position_prior(rank, depth)
        blended.append(blend_weight * score + (1.0 - blend_weight) * prior)
    return tuple(blended)


def significant_query_tokens(query: str) -> frozenset[str]:
    """Significant query tokens: alphabetic runs of at least three characters.

    Stopword-ish short tokens never count toward an exact-hit determination,
    so a query like "how is it stored" still requires "stored" coverage.
    """
    return frozenset(token for token in _TOKEN.findall(query.casefold()) if len(token) >= 3)


def exact_hit_tokens(query: str, text: str, min_tokens: int = 1) -> bool:
    """True when every significant query token appears in the evidence text.

    An exact high-confidence hit is a candidate whose text covers the query's
    full significant token set (at least ``min_tokens`` such tokens exist in
    the query). This is a pure lexical check: the reranker never invents
    evidence, and a candidate that already matches the query token-for-token
    is never silently demoted below the citation floor by learned scores.
    """
    if min_tokens < 1:
        raise ValueError("min_tokens must be positive")
    query_tokens = significant_query_tokens(query)
    if len(query_tokens) < min_tokens:
        return False
    text_tokens = set(_TOKEN.findall(text.casefold()))
    return query_tokens <= text_tokens


def enforce_top_rank_protection(
    ordered: tuple[Evidence, ...],
    protected_ids: frozenset[str],
    floor: int,
) -> tuple[Evidence, ...]:
    """Guarantee every protected candidate ranks at or above the citation floor.

    A protected candidate found below position ``floor`` is moved up to
    position ``floor`` (others shift down, preserving their relative order),
    so the learned reranker can demote an exact high-confidence hit only
    within the cited window — never below it. Identity is preserved (this is
    a permutation), ties are untouched, and repeated applications converge
    because each pass fixes every violation.
    """
    if floor <= 0:
        raise ValueError("floor must be positive")
    if not protected_ids:
        return ordered
    if not protected_ids <= {item.evidence_id for item in ordered}:
        raise ValueError("protected IDs must exist in the ordered candidates")
    if floor >= len(ordered):
        return ordered
    result = list(ordered)
    for _ in range(len(result)):  # bounded passes: each pass fixes all violations
        moved = False
        for position, item in enumerate(result, start=1):
            if item.evidence_id in protected_ids and position > floor:
                candidate = result.pop(position - 1)
                result.insert(floor - 1, candidate)
                moved = True
                break
        if not moved:
            break
    return tuple(result)


@runtime_checkable
class RerankClient(Protocol):
    """Internal raw reranking-client boundary (below the application ports).

    Adapters implement this protocol against a pinned
    :class:`healthcare_rag.retrieval.candidates.RerankerModelIdentity`; the
    core never imports a reranking SDK. The client returns exactly one finite
    raw score per input text, in input order; the stage pairs scores with
    candidate identities and validates identity preservation, never trusting
    the client's pairing.
    """

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order."""
        ...


@runtime_checkable
class EvidenceRetriever(Protocol):
    """Structural evidence-retrieval boundary below the application ports.

    The application-owned :class:`Retriever` port satisfies this protocol
    structurally; the stage declares it locally so the retrieval core never
    imports the application layer (import-linter ``core-lower-bounds``).
    """

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return the inner retriever's bounded, provenance-bearing evidence."""
        ...


class RerankStage:
    """Compose learned reranking over an inner retriever with identity guarantees.

    ``retrieve`` runs the inner retriever, reranks the bounded
    ``rerank_depth`` prefix through the client with query-local
    normalization and a position-aware blend, enforces top-rank protection
    (an exact high-confidence top hit never leaves the cited window), and
    applies bounded evidence diversity before returning at most
    ``final_depth`` candidates. Identity is never violated: the rerank step
    itself is enforced by :func:`apply_rerank_scores`, and the diversity
    step only ever drops candidates (never invents or duplicates them), with
    protected top hits always preserved. Provider faults propagate
    (``RetrievalUnavailable`` from the adapter) — there is no silent fallback
    to the un-reranked list. :meth:`rerank_observation` exposes the
    identity-preserving before/after ID trace for evaluation harnesses.
    """

    def __init__(
        self,
        retriever: EvidenceRetriever,
        client: RerankClient,
        *,
        rerank_depth: int,
        final_depth: int,
        blend_weight: float = 0.6,
        top_rank_protection: bool = True,
        min_exact_tokens: int = 1,
        max_per_section: int = 2,
        max_per_page: int = 2,
        preserve_top_n: int = 1,
    ) -> None:
        if rerank_depth <= 0:
            raise ValueError("rerank_depth must be positive")
        if not 0 < final_depth <= rerank_depth:
            raise ValueError("require 0 < final_depth <= rerank_depth")
        if not 0 <= blend_weight <= 1 or not math.isfinite(blend_weight):
            raise ValueError("blend_weight must be a finite value in [0, 1]")
        if min_exact_tokens < 1:
            raise ValueError("min_exact_tokens must be positive")
        if max_per_section < 1 or max_per_page < 1:
            raise ValueError("diversity caps must be positive")
        if not 0 <= preserve_top_n <= final_depth:
            raise ValueError("preserve_top_n must be within [0, final_depth]")
        self._retriever = retriever
        self._client = client
        self._rerank_depth = rerank_depth
        self._final_depth = final_depth
        self._blend_weight = float(blend_weight)
        self._top_rank_protection = top_rank_protection
        self._min_exact_tokens = min_exact_tokens
        self._max_per_section = max_per_section
        self._max_per_page = max_per_page
        self._preserve_top_n = preserve_top_n
        self._before: tuple[str, ...] | None = None
        self._after_rerank: tuple[str, ...] | None = None

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return the reranked, diversified, bounded evidence list."""
        base = await self._retriever.retrieve(query, products)
        before = tuple(item.evidence_id for item in base)
        after_rerank = before
        self._before = before
        self._after_rerank = after_rerank
        if len(base) <= 1:
            # Nothing to rerank; identity is preserved trivially.
            return base
        prefix = base[: self._rerank_depth]
        texts = tuple(item.text for item in prefix)
        scores = await self._client.rerank(query, texts)
        if len(scores) != len(texts):
            raise ValueError("reranker returned a score count that does not match its input")
        scored = tuple(
            RerankScore(
                evidence_id=item.evidence_id,
                source_rank=rank,
                raw_score=score,
            )
            for rank, (item, score) in enumerate(zip(prefix, scores, strict=True), start=1)
        )
        normalized = normalize_rerank_scores(tuple(item.raw_score for item in scored))
        blended = blend_rerank_scores(
            normalized_rerank=normalized,
            source_rank=tuple(item.source_rank for item in scored),
            blend_weight=self._blend_weight,
            depth=len(scored),
        )
        reranked = apply_rerank_scores(
            base,
            tuple(
                RerankScore(
                    evidence_id=item.evidence_id,
                    source_rank=item.source_rank,
                    raw_score=score,
                )
                for item, score in zip(scored, blended, strict=True)
            ),
            rerank_depth=self._rerank_depth,
        )
        after_rerank = tuple(item.evidence_id for item in reranked)
        protected: frozenset[str] = frozenset()
        if self._top_rank_protection:
            top = base[0]
            if exact_hit_tokens(query, top.text, self._min_exact_tokens):
                protected = frozenset({top.evidence_id})
                reranked = enforce_top_rank_protection(reranked, protected, floor=self._final_depth)
        after_rerank = tuple(item.evidence_id for item in reranked)
        self._after_rerank = after_rerank
        return select_diverse(
            reranked,
            final_depth=self._final_depth,
            max_per_section=self._max_per_section,
            max_per_page=self._max_per_page,
            preserve_top_n=self._preserve_top_n,
            protected=protected,
        )

    def rerank_observation(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """Expose the identity-preserving before/after rerank ID trace.

        The trace covers the rerank step only (before the diversity
        selection), so an evaluation harness can verify that reranking never
        invented, dropped, or duplicated a candidate ID; the final returned
        list may be a bounded subset of it by design.
        """
        if self._before is None:
            return None
        before = self._before
        after = self._after_rerank
        if after is None:
            return None
        return (before, after)

    def close(self) -> None:
        """Close the inner retriever when it owns closable resources.

        The stage is a composition: it closes only the inner retriever it
        was given, never a caller-supplied client. Closing is delegated to
        the inner retriever's own ``close`` when present (idempotent).
        """
        close = getattr(self._retriever, "close", None)
        if close is not None:
            close()
