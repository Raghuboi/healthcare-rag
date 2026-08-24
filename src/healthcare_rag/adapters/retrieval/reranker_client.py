"""Generic HTTP reranking client: one bounded call, one finite score per input.

Implements :class:`healthcare_rag.retrieval.reranking.RerankClient` against
the standard index-based rerank wire shape used by TEI-compatible services: a
POST with ``{"query": ..., "texts": [...], "top_n": ...}`` returns a JSON
array of ``{"index": ..., "score": ...}`` objects — one entry per input, in
any order. :func:`_parse_rerank_response` maps scores back to input order by
``index`` and rejects any response that is not exactly one finite score per
input position (duplicate, missing, out-of-range, or non-finite entries fail
closed), so the core stage never sees a corrupted pairing.

The client is deliberately minimal and bounded: the default ``timeout`` is a
short bounded client timeout and the default ``max_retries`` is zero — every
per-request rerank is exactly ONE bounded HTTP call, never a retry stack
(the capability plan resolves reranking once at startup; a request-time
failure abstains through ``RetrievalUnavailable``). ``max_retries`` remains
an explicit opt-in for operators who want bounded retries.

``TEIRerankClient`` is a backward-compatible alias of the same generic
client, kept for the pinned adapter contract tests; new code should use
:class:`HttpRerankClient` and :func:`verify_reranker_identity` remains the
optional TEI-style identity pin (the capability resolver itself never
depends on it).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.error
import urllib.request

from healthcare_rag.application.errors import RetrievalUnavailable

_RERANK_PATH = "/rerank"
_INFO_PATH = "/info"
_HEALTH_PATH = "/health"

#: Default bounded client timeout: one rerank call must stay inside the
#: retrieval/reranking stage budget (5 s), so a dead service fails fast
#: instead of stacking a 60 s SDK timeout behind the stage deadline.
DEFAULT_TIMEOUT_SECONDS = 5.0


class HttpRerankClient:
    """Async-face, sync-core generic HTTP ``/rerank`` client, one bounded call.

    Construction is pure configuration; the first network call happens on the
    first ``rerank``/``health``/``info`` call. The wire contract is the
    standard index-based rerank shape, and every response is validated by
    :func:`_parse_rerank_response` before any score reaches the reranking
    stage. Paths are configurable so any HTTP reranking service (TEI, Jina,
    a local proxy) with the same wire shape can be used.
    """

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
                    text = response.read().decode("utf-8")
                    # TEI's /health answers 200 with an empty body; that is a
                    # healthy signal, not a malformed payload.
                    if not text.strip():
                        return {}
                    return json.loads(text)
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RetrievalUnavailable(
                    f"reranking service returned status {error.code}"
                ) from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RetrievalUnavailable("reranking service is unreachable") from (
                    last_error or error
                )
        raise RetrievalUnavailable("reranking service is unreachable") from last_error

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        """Return one finite raw score per input text, in input order.

        Empty input returns immediately without touching the network; any
        non-empty input is exactly one bounded HTTP call.
        """
        if not texts:
            return ()
        payload = {"query": query, "texts": list(texts), "top_n": len(texts)}
        response = await asyncio.to_thread(self._request, "POST", self._rerank_path, payload)
        return _parse_rerank_response(response, len(texts))

    def health(self) -> dict[str, object]:
        """``GET {health_path}`` payload (raises RetrievalUnavailable when down)."""
        result = self._request("GET", self._health_path, None)
        if not isinstance(result, dict):
            raise RetrievalUnavailable("reranking service /health returned an unexpected shape")
        return result

    def info(self) -> dict[str, object]:
        """``GET {info_path}`` payload (model identity; typed failures)."""
        result = self._request("GET", self._info_path, None)
        if not isinstance(result, dict):
            raise RetrievalUnavailable("reranking service /info returned an unexpected shape")
        return result


TEIRerankClient = HttpRerankClient
"""Backward-compatible alias of the generic HTTP client (frozen contract)."""


def _parse_rerank_response(payload: object, expected: int) -> tuple[float, ...]:
    """Validate and reorder a rerank response into input order.

    The response must be a list of exactly ``expected`` objects, each with an
    integer ``index`` in ``[0, expected)`` and a finite numeric ``score``,
    covering every input position exactly once. Any other shape fails closed
    with :class:`RetrievalUnavailable` — a corrupted response is a provider
    fault, never a candidate reordering.
    """
    if not isinstance(payload, list) or len(payload) != expected:
        raise RetrievalUnavailable("reranking service returned an unexpected response shape")
    by_index: dict[int, float] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            raise RetrievalUnavailable("reranking service returned a malformed entry")
        index = entry.get("index")
        score = entry.get("score")
        if not isinstance(index, int) or not 0 <= index < expected:
            raise RetrievalUnavailable("reranking service returned an invalid index")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise RetrievalUnavailable("reranking service returned a non-numeric score")
        value = float(score)
        if not math.isfinite(value):
            raise RetrievalUnavailable("reranking service returned a non-finite score")
        if index in by_index:
            raise RetrievalUnavailable("reranking service returned a duplicate index")
        by_index[index] = value
    if sorted(by_index) != list(range(expected)):
        raise RetrievalUnavailable("reranking service omitted an input position")
    return tuple(by_index[index] for index in range(expected))


def verify_reranker_identity(
    client: HttpRerankClient,
    expected_model_id: str,
    expected_revision: str,
) -> dict[str, str]:
    """Verify the live service serves the pinned model at the pinned revision.

    Optional TEI-style identity pin for operators who pin the reranker model:
    returns the observed ``model_id``/``model_sha`` for evidence; raises
    :class:`RetrievalUnavailable` when the service identity disagrees with
    the pin. The capability resolver does not depend on this check — it
    treats the external reranker as configured + healthy via the probe.
    """
    info = client.info()
    model_id = info.get("model_id")
    model_sha = info.get("model_sha")
    if model_id != expected_model_id:
        raise RetrievalUnavailable(
            f"reranking service model {model_id!r} disagrees with pinned {expected_model_id!r}"
        )
    if model_sha != expected_revision:
        raise RetrievalUnavailable(
            f"reranking service revision {model_sha!r} disagrees with pinned {expected_revision!r}"
        )
    return {"model_id": str(model_id), "model_sha": str(model_sha)}


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "HttpRerankClient",
    "TEIRerankClient",
    "_parse_rerank_response",
    "verify_reranker_identity",
]
