"""Local FlashRank cross-encoder reranker: lazy import, one bounded call.

The lightweight local reranker of the capability plan: when no external
reranker is configured (or the external one is unhealthy), the auto plan
selects this adapter and the composition root injects it into the reranking
stage as the ``RerankClient``.

The ``flashrank`` library stays optional at import time: the module is
loaded lazily through :func:`importlib.import_module` inside the first
``rerank`` call (the default install never imports it at package load), and
:func:`flashrank_available` is the startup probe the capability resolver
consumes. The first rerank call downloads the small (~4 MB) ONNX model once
via ``cache_dir`` and runs the ranker in a worker thread so the event loop
is never blocked; every request is exactly one bounded rerank call, and the
returned scores are mapped back to input order by passage id and validated
(finite, complete, one per input) before any score reaches the reranking
stage — a corrupted response fails closed with ``RetrievalUnavailable``.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import math
from collections.abc import Callable
from numbers import Real
from typing import Any

from healthcare_rag.application.errors import RetrievalUnavailable

#: Default FlashRank model: the small default cross-encoder (~4 MB) that
#: downloads on first use; operators pin a larger model via ``model_name``.
DEFAULT_FLASHRANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
DEFAULT_FLASHRANK_MAX_LENGTH = 128

#: Callable building one FlashRank ``RerankRequest`` from a query and the
#: passage list; injectable so tests never need the optional SDK.
RequestBuilder = Callable[[str, list[dict[str, object]]], object]


def _flashrank_module() -> Any:
    """Import the optional ``flashrank`` module on first use.

    ``importlib`` keeps the dependency import lazy and fully typed through
    ``Any`` — no missing-import suppressions are needed whether or not the
    library is installed in the current environment.
    """
    return importlib.import_module("flashrank")


def flashrank_available() -> bool:
    """True when the optional ``flashrank`` library is importable.

    The startup probe behind ``CapabilityProbe.local_reranker_available``:
    a ``find_spec`` check only, never downloads a model and never raises.
    """
    return importlib.util.find_spec("flashrank") is not None


def _flashrank_request(query: str, passages: list[dict[str, object]]) -> object:
    """Build a FlashRank ``RerankRequest`` through the lazy module import."""
    return _flashrank_module().RerankRequest(query=query, passages=passages)


def _scores_in_input_order(results: object, expected: int) -> tuple[float, ...]:
    """Map FlashRank results (passage id -> score) back to input order.

    FlashRank returns one entry per input passage carrying the original
    ``id``; this validates the response (exactly one finite score per input
    position, covering every position) and returns scores in input order.
    Any other shape is a provider fault and fails closed.
    """
    if not isinstance(results, list):
        raise RetrievalUnavailable("flashrank returned an unexpected response shape")
    scores: list[float | None] = [None] * expected
    for entry in results:
        if not isinstance(entry, dict):
            raise RetrievalUnavailable("flashrank returned a malformed entry")
        raw_id = entry.get("id")
        raw_score = entry.get("score")
        if not isinstance(raw_id, int) or not 0 <= raw_id < expected:
            raise RetrievalUnavailable("flashrank returned an invalid passage id")
        if isinstance(raw_score, bool) or not isinstance(raw_score, Real):
            raise RetrievalUnavailable("flashrank returned a non-numeric score")
        value = float(raw_score)
        if not math.isfinite(value):
            raise RetrievalUnavailable("flashrank returned a non-finite score")
        if scores[raw_id] is not None:
            raise RetrievalUnavailable("flashrank returned a duplicate passage id")
        scores[raw_id] = value
    ordered: list[float] = []
    for score in scores:
        if score is None:
            raise RetrievalUnavailable("flashrank omitted an input passage")
        ordered.append(score)
    return tuple(ordered)


class FlashRankReranker:
    """Local cross-encoder reranker implementing the ``RerankClient`` protocol.

    Construction is pure configuration and never imports ``flashrank``; the
    module import and the model load happen on the first ``rerank`` call,
    which runs in a worker thread. ``ranker``/``request_builder`` are
    injection seams for tests; production callers omit them. Provider faults
    (missing SDK, malformed output) map to ``RetrievalUnavailable`` (or
    ``RuntimeError`` for the missing optional dependency) so the application
    abstains.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_FLASHRANK_MODEL,
        max_length: int = DEFAULT_FLASHRANK_MAX_LENGTH,
        cache_dir: str | None = None,
        ranker: Any = None,
        request_builder: RequestBuilder | None = None,
    ) -> None:
        self._model_name = model_name
        self._max_length = max_length
        self._cache_dir = cache_dir
        self._ranker: Any = ranker
        self._request_builder = request_builder or _flashrank_request

    def _load_ranker(self) -> Any:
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
        if self._cache_dir is None:
            self._ranker = ranker_cls(
                model_name=self._model_name,
                max_length=self._max_length,
            )
        else:
            self._ranker = ranker_cls(
                model_name=self._model_name,
                max_length=self._max_length,
                cache_dir=self._cache_dir,
            )
        return self._ranker

    def prepare(self) -> None:
        """Load the pinned local model now, failing before requests are served."""
        self._load_ranker()

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order.

        Exactly one bounded rerank call per request (empty input skips the
        model entirely); the flashrank SDK call is synchronous, so it runs
        in a worker thread and never blocks the event loop.
        """
        if not texts:
            return ()
        ranker = self._load_ranker()
        passages = [{"id": index, "text": text} for index, text in enumerate(texts)]
        request = self._request_builder(query, passages)

        def _run() -> object:
            return ranker.rerank(request)

        results = await asyncio.to_thread(_run)
        return _scores_in_input_order(results, len(texts))


__all__ = [
    "DEFAULT_FLASHRANK_MAX_LENGTH",
    "DEFAULT_FLASHRANK_MODEL",
    "FlashRankReranker",
    "RequestBuilder",
    "flashrank_available",
]
