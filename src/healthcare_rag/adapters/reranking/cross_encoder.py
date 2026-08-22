"""Lazy local CrossEncoder and bounded retrieval-stage adapter."""

from __future__ import annotations

import time
from importlib import import_module
from pathlib import Path
from typing import Protocol

from healthcare_rag.application.errors import RerankerUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.reranking import (
    RerankerConfig,
    RerankScore,
    apply_rerank_scores,
)


class BaseRetriever(Protocol):
    """Minimal retrieval dependency accepted by the reranking stage."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]: ...


class EvidenceReranker(Protocol):
    """Minimal evidence reordering contract used by the pipeline."""

    async def rerank(
        self, query: str, candidates: tuple[Evidence, ...]
    ) -> tuple[Evidence, ...]: ...


class NoReranker:
    """Identity reranker for explicitly disabled second-stage ranking."""

    async def rerank(self, query: str, candidates: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
        """Return candidates unchanged and perform no model work."""
        del query
        return candidates


class CrossEncoderReranker:
    """Explicitly constructed local model; no import or download at module load."""

    def __init__(self, config: RerankerConfig) -> None:
        started = time.perf_counter()
        try:
            sentence_transformers = import_module("sentence_transformers")
            self._model = sentence_transformers.CrossEncoder(
                config.model_id,
                revision=config.model_revision,
                max_length=config.max_length,
            )
        except (ImportError, OSError, ValueError) as error:
            raise RerankerUnavailable("cross-encoder model is unavailable") from error
        self._config = config
        self.load_milliseconds = (time.perf_counter() - started) * 1000
        self.last_inference_milliseconds: float | None = None
        self.inference_milliseconds: list[float] = []
        footprint = self._model.model.get_memory_footprint()
        self.model_memory_bytes = int(footprint) if isinstance(footprint, int) else None
        self.model_artifact_bytes = _model_artifact_bytes(config)

    async def rerank(self, query: str, candidates: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
        """Score the bounded prefix and preserve the complete candidate ID roster."""
        bounded = candidates[: self._config.rerank_depth]
        if not bounded:
            self.last_inference_milliseconds = 0.0
            return candidates
        pairs = [(query, item.text) for item in bounded]
        started = time.perf_counter()
        try:
            predicted = self._model.predict(
                pairs,
                batch_size=self._config.batch_size,
                show_progress_bar=False,
            )
            values = predicted.tolist()
        except (OSError, ValueError, TypeError) as error:
            raise RerankerUnavailable("cross-encoder inference failed") from error
        self.last_inference_milliseconds = (time.perf_counter() - started) * 1000
        self.inference_milliseconds.append(self.last_inference_milliseconds)
        if not isinstance(values, list) or len(values) != len(bounded):
            raise RerankerUnavailable("cross-encoder returned an invalid score roster")
        try:
            scores = tuple(
                RerankScore(
                    evidence_id=item.evidence_id,
                    source_rank=rank,
                    raw_score=float(value),
                )
                for rank, (item, value) in enumerate(zip(bounded, values, strict=True), start=1)
            )
            return apply_rerank_scores(
                candidates,
                scores,
                rerank_depth=self._config.rerank_depth,
            )
        except (TypeError, ValueError) as error:
            raise RerankerUnavailable("cross-encoder score contract failed") from error


class RerankingRetriever:
    """Apply an optional/required reranker after bounded high-recall retrieval."""

    def __init__(
        self,
        base: BaseRetriever,
        reranker: EvidenceReranker,
        config: RerankerConfig,
        *,
        output_limit: int,
        trace: list[str] | None = None,
    ) -> None:
        self._base = base
        self._reranker = reranker
        self._config = config
        self._output_limit = output_limit
        self._trace = trace
        self._last_before: tuple[str, ...] | None = None
        self._last_after: tuple[str, ...] | None = None

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Retrieve, rerank, and apply the explicit required/fallback outage policy."""
        candidates = await self._base.retrieve(query, products)
        bounded = candidates[: self._config.candidate_depth]
        try:
            reranked = await self._reranker.rerank(query, bounded)
        except RerankerUnavailable:
            self._last_before = None
            self._last_after = None
            if self._config.required:
                raise
            if self._trace is not None:
                self._trace.append("reranker_fallback")
            return bounded[: self._output_limit]
        if self._trace is not None:
            self._trace.append("reranker_applied")
        self._last_before = tuple(item.evidence_id for item in bounded)
        self._last_after = tuple(item.evidence_id for item in reranked)
        return reranked[: self._output_limit]

    def rerank_observation(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """Expose the latest before/after ID roster for deterministic eval tracing."""
        if self._last_before is None or self._last_after is None:
            return None
        return self._last_before, self._last_after


def _model_artifact_bytes(config: RerankerConfig) -> int | None:
    """Measure the cached safetensors artifact without downloading it."""
    try:
        hub = import_module("huggingface_hub")
        cached = hub.try_to_load_from_cache(
            config.model_id,
            "model.safetensors",
            revision=config.model_revision,
        )
    except (ImportError, OSError, ValueError):
        return None
    if isinstance(cached, str):
        path = Path(cached)
        if path.is_file():
            return path.stat().st_size
    return None
