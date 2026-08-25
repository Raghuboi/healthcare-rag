"""Single ranking owner: fusion, diversity, learned reranking, clients."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from numbers import Real
from types import ModuleType
from typing import Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.application.errors import RetrievalUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import EVIDENCE_ID_MAX, EVIDENCE_ID_MIN


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Evidence]],
    *,
    rrf_k: int,
    weights: Sequence[float],
    candidate_depth: int,
) -> tuple[Evidence, ...]:
    """Fuse ranks only across independently ranked evidence lists."""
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
                raise ValueError("a ranking contains duplicate evidence")
            seen.add(item.evidence_id)
            scores[item.evidence_id] = scores.get(item.evidence_id, 0.0) + weight / (
                rrf_k + position
            )
            best.setdefault(item.evidence_id, item)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return tuple(
        best[evidence_id].model_copy(update={"score": score}) for evidence_id, score in ordered
    )


def content_hash(text: str) -> str:
    """SHA-256 of the normalized text: the dedup identity of a candidate."""
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def select_diverse(
    candidates: Iterable[Evidence],
    *,
    final_depth: int,
    max_per_section: int = 2,
    max_per_page: int = 2,
    preserve_top_n: int = 1,
    protected: frozenset[str] = frozenset(),
) -> tuple[Evidence, ...]:
    """Select at most ``final_depth`` diverse candidates in reranked order."""
    if final_depth <= 0:
        raise ValueError("final_depth must be positive")
    if max_per_section <= 0 or max_per_page <= 0:
        raise ValueError("diversity caps must be positive")
    if not 0 <= preserve_top_n <= final_depth:
        raise ValueError("preserve_top_n must be within [0, final_depth]")
    ordered = tuple(candidates)
    if not protected <= {item.evidence_id for item in ordered}:
        raise ValueError("protected IDs must exist among the candidates")
    selected: list[Evidence] = []
    seen_hashes: set[str] = set()
    section_counts: defaultdict[str, int] = defaultdict(int)
    page_counts: defaultdict[int | None, int] = defaultdict(int)

    def record(item: Evidence) -> None:
        selected.append(item)
        seen_hashes.add(content_hash(item.text))
        section_counts[item.section or ""] += 1
        page_counts[item.page_numbers[0] if item.page_numbers else None] += 1

    for position, item in enumerate(ordered, start=1):
        if len(selected) >= final_depth:
            break
        if position <= preserve_top_n or item.evidence_id in protected:
            record(item)
            continue
        if content_hash(item.text) in seen_hashes:
            continue
        if section_counts[item.section or ""] >= max_per_section:
            continue
        page = item.page_numbers[0] if item.page_numbers else None
        if page is not None and page_counts[page] >= max_per_page:
            continue
        record(item)
    return tuple(selected)


#: Pinned reranker identity served by the compose stack (TEI cross-encoder;
#: the revision is the immutable HF revision the service pins).
RERANKER_MODEL_ID = "Alibaba-NLP/gte-multilingual-reranker-base"
RERANKER_MODEL_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"

#: Significant query tokens are alphabetic runs of at least this many
#: characters; shorter tokens never count toward an exact-hit determination.
_MIN_SIGNIFICANT_TOKEN = 3

_TOKEN = re.compile(r"[a-z0-9]+")


class RerankScore(StrictModel):
    """One bounded-input candidate and its finite raw reranker score."""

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
    """Apply scores to a bounded prefix while preserving every candidate ID."""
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
    """Map a query-local score set to ``[0, 1]`` without reordering anything."""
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
    """Linear position prior over the bounded input: rank 1 gets 1.0, the last rank ``1/depth``."""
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
    """Blend normalized learned scores with the fused order position prior."""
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
    """Significant query tokens: alphabetic runs of at least three characters."""
    return frozenset(token for token in _TOKEN.findall(query.casefold()) if len(token) >= 3)


def exact_hit_tokens(query: str, text: str, min_tokens: int = 1) -> bool:
    """True when every significant query token appears in the evidence text."""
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
    """Guarantee every protected candidate ranks at or above the citation floor."""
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
    """Raw reranking-client boundary (below the application ports)."""

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order."""
        ...


@runtime_checkable
class EvidenceRetriever(Protocol):
    """Structural evidence-retrieval boundary below the application ports."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return the inner retriever's bounded, provenance-bearing evidence."""
        ...


class RerankStage:
    """Compose learned reranking over an inner retriever with identity guarantees."""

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
        self._before = before
        self._after_rerank = before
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
        protected: frozenset[str] = frozenset()
        if self._top_rank_protection:
            top = base[0]
            if exact_hit_tokens(query, top.text, self._min_exact_tokens):
                protected = frozenset({top.evidence_id})
                reranked = enforce_top_rank_protection(reranked, protected, floor=self._final_depth)
        self._after_rerank = tuple(item.evidence_id for item in reranked)
        return select_diverse(
            reranked,
            final_depth=self._final_depth,
            max_per_section=self._max_per_section,
            max_per_page=self._max_per_page,
            preserve_top_n=self._preserve_top_n,
            protected=protected,
        )

    def rerank_observation(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """Expose the identity-preserving before/after rerank ID trace."""
        if self._before is None or self._after_rerank is None:
            return None
        return (self._before, self._after_rerank)

    def close(self) -> None:
        """Close the inner retriever when it owns closable resources (idempotent)."""
        close = getattr(self._retriever, "close", None)
        if close is not None:
            close()


#: Default FlashRank model: the small default cross-encoder (~4 MB) that
#: downloads on first use; operators pin a larger model via ``model_name``.
DEFAULT_FLASHRANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
DEFAULT_FLASHRANK_MAX_LENGTH = 128

#: Callable building one FlashRank ``RerankRequest``; injectable for tests.
RequestBuilder = Callable[[str, list[dict[str, object]]], object]


class _FlashRankRanker(Protocol):
    """Structural ranker seam: anything with a synchronous ``rerank`` call."""

    def rerank(self, request: object) -> object: ...


def _flashrank_module() -> ModuleType:
    """Import the optional ``flashrank`` module on first use."""
    return importlib.import_module("flashrank")


def flashrank_available() -> bool:
    """True when the optional ``flashrank`` library is importable (find_spec only)."""
    return importlib.util.find_spec("flashrank") is not None


def _flashrank_request(query: str, passages: list[dict[str, object]]) -> object:
    """Build a FlashRank ``RerankRequest`` through the lazy module import."""
    return _flashrank_module().RerankRequest(query=query, passages=passages)


def _scores_in_input_order(results: object, expected: int) -> tuple[float, ...]:
    """Map FlashRank results (passage id -> score) back to input order."""
    if not isinstance(results, list):
        raise RetrievalUnavailableError("flashrank returned an unexpected response shape")
    scores: list[float | None] = [None] * expected
    for entry in results:
        if not isinstance(entry, dict):
            raise RetrievalUnavailableError("flashrank returned a malformed entry")
        raw_id = entry.get("id")
        raw_score = entry.get("score")
        if not isinstance(raw_id, int) or not 0 <= raw_id < expected:
            raise RetrievalUnavailableError("flashrank returned an invalid passage id")
        if isinstance(raw_score, bool) or not isinstance(raw_score, Real):
            raise RetrievalUnavailableError("flashrank returned a non-numeric score")
        value = float(raw_score)
        if not math.isfinite(value):
            raise RetrievalUnavailableError("flashrank returned a non-finite score")
        if scores[raw_id] is not None:
            raise RetrievalUnavailableError("flashrank returned a duplicate passage id")
        scores[raw_id] = value
    ordered: list[float] = []
    for score in scores:
        if score is None:
            raise RetrievalUnavailableError("flashrank omitted an input passage")
        ordered.append(score)
    return tuple(ordered)


class FlashRankReranker:
    """Local cross-encoder reranker implementing the ``RerankClient`` protocol."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_FLASHRANK_MODEL,
        max_length: int = DEFAULT_FLASHRANK_MAX_LENGTH,
        cache_dir: str | None = None,
        ranker: _FlashRankRanker | None = None,
        request_builder: RequestBuilder | None = None,
    ) -> None:
        self._model_name = model_name
        self._max_length = max_length
        self._cache_dir = cache_dir
        self._ranker: _FlashRankRanker | None = ranker
        self._request_builder = request_builder or _flashrank_request

    def _load_ranker(self) -> _FlashRankRanker:
        """Return the ranker, importing the optional SDK on first use."""
        if self._ranker is not None:
            return self._ranker
        try:
            ranker_cls = _flashrank_module().Ranker
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "flashrank is not installed; add the flashrank dependency or "
                "configure an external reranker"
            ) from error
        kwargs: dict[str, object] = {
            "model_name": self._model_name,
            "max_length": self._max_length,
        }
        if self._cache_dir is not None:
            kwargs["cache_dir"] = self._cache_dir
        ranker: _FlashRankRanker = ranker_cls(**kwargs)
        self._ranker = ranker
        return ranker

    def prepare(self) -> None:
        """Load the pinned local model now, failing before requests are served."""
        self._load_ranker()

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order."""
        if not texts:
            return ()
        ranker = self._load_ranker()
        passages = [{"id": index, "text": text} for index, text in enumerate(texts)]
        request = self._request_builder(query, passages)

        def _run() -> object:
            return ranker.rerank(request)

        results = await asyncio.to_thread(_run)
        return _scores_in_input_order(results, len(texts))


_RERANK_PATH = "/rerank"
_INFO_PATH = "/info"
_HEALTH_PATH = "/health"

#: Default bounded client timeout: one rerank call must stay inside the
#: retrieval/reranking stage budget (5 s), so a dead service fails fast.
DEFAULT_TIMEOUT_SECONDS = 5.0


class HttpRerankClient:
    """Async-face, sync-core generic HTTP ``/rerank`` client, one bounded call."""

    def __init__(
        self,
        base_url: str,
        *,
        rerank_path: str = _RERANK_PATH,
        health_path: str = _HEALTH_PATH,
        info_path: str = _INFO_PATH,
        max_retries: int = 0,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._base_url = base_url.rstrip("/")
        self._rerank_path = rerank_path
        self._health_path = health_path
        self._info_path = info_path
        self._max_retries = max_retries
        self._timeout = timeout

    def _request(self, method: str, path: str, payload: object | None) -> object:
        """One bounded HTTP request; typed failures on exhaustion."""
        url = f"{self._base_url}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    body = response.read().decode("utf-8")
                    if not body.strip():
                        return None
                    return json.loads(body)
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RetrievalUnavailableError(
                    f"reranking service returned status {error.code}"
                ) from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RetrievalUnavailableError("reranking service is unreachable") from (
                    last_error or error
                )
        raise RetrievalUnavailableError("reranking service is unreachable") from last_error

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order."""
        if not texts:
            return ()
        payload = {"query": query, "texts": list(texts), "top_n": len(texts)}
        response = await asyncio.to_thread(self._request, "POST", self._rerank_path, payload)
        return _parse_rerank_response(response, len(texts))

    def health(self) -> dict[str, object]:
        """``GET {health_path}`` readiness: a 200 status alone is healthy."""
        result = self._request("GET", self._health_path, None)
        if result is None:
            return {}
        if not isinstance(result, dict):
            raise RetrievalUnavailableError(
                "reranking service /health returned an unexpected shape"
            )
        return result

    def info(self) -> dict[str, object]:
        """``GET {info_path}`` payload (model identity; typed failures)."""
        result = self._request("GET", self._info_path, None)
        if result is None:
            raise RetrievalUnavailableError("reranking service /info returned an empty body")
        if not isinstance(result, dict):
            raise RetrievalUnavailableError("reranking service /info returned an unexpected shape")
        return result


def _parse_rerank_response(payload: object, expected: int) -> tuple[float, ...]:
    """Validate and reorder a rerank response into input order."""
    if not isinstance(payload, list) or len(payload) != expected:
        raise RetrievalUnavailableError("reranking service returned an unexpected response shape")
    by_index: dict[int, float] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            raise RetrievalUnavailableError("reranking service returned a malformed entry")
        index = entry.get("index")
        score = entry.get("score")
        if not isinstance(index, int) or not 0 <= index < expected:
            raise RetrievalUnavailableError("reranking service returned an invalid index")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise RetrievalUnavailableError("reranking service returned a non-numeric score")
        value = float(score)
        if not math.isfinite(value):
            raise RetrievalUnavailableError("reranking service returned a non-finite score")
        if index in by_index:
            raise RetrievalUnavailableError("reranking service returned a duplicate index")
        by_index[index] = value
    if sorted(by_index) != list(range(expected)):
        raise RetrievalUnavailableError("reranking service omitted an input position")
    return tuple(by_index[index] for index in range(expected))


def verify_reranker_identity(
    client: HttpRerankClient,
    expected_model_id: str,
    expected_revision: str,
) -> dict[str, str]:
    """Verify the live reranker identity against the pinned model."""
    info = client.info()
    model_id = info.get("model_id")
    model_sha = info.get("model_sha")
    if model_id != expected_model_id:
        raise RetrievalUnavailableError(
            f"reranking service model {model_id!r} disagrees with pinned {expected_model_id!r}"
        )
    if model_sha != expected_revision:
        raise RetrievalUnavailableError(
            f"reranking service revision {model_sha!r} disagrees with pinned {expected_revision!r}"
        )
    return {"model_id": str(model_id), "model_sha": str(model_sha)}


__all__ = [
    "DEFAULT_FLASHRANK_MAX_LENGTH",
    "DEFAULT_FLASHRANK_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "RERANKER_MODEL_ID",
    "RERANKER_MODEL_REVISION",
    "FlashRankReranker",
    "HttpRerankClient",
    "RequestBuilder",
    "RerankClient",
    "RerankScore",
    "RerankStage",
    "_parse_rerank_response",
    "apply_rerank_scores",
    "blend_rerank_scores",
    "content_hash",
    "enforce_top_rank_protection",
    "exact_hit_tokens",
    "flashrank_available",
    "normalize_rerank_scores",
    "position_prior",
    "reciprocal_rank_fusion",
    "select_diverse",
    "significant_query_tokens",
    "verify_reranker_identity",
]
