"""TEI reranking client adapter: one finite score per input text, fail closed.

Implements :class:`healthcare_rag.retrieval.reranking.RerankClient` against
the pinned TEI 1.9.3 ``/rerank`` wire shape (verified live): a POST with
``{"query": ..., "texts": [...], "top_n": ...}`` returns a JSON array of
``{"index": ..., "score": ...}`` objects — one entry per input, in any order.
The adapter maps scores back to input order by ``index`` and rejects any
response that is not exactly one finite score per input position (duplicate,
missing, out-of-range, or non-finite entries fail closed), so the core stage
never sees a corrupted pairing.

Provider faults (network errors, 429/5xx after bounded retries, 4xx client
errors, malformed bodies) raise
:class:`healthcare_rag.application.errors.RetrievalUnavailable` — the
application treats an unavailable reranker exactly like an unavailable
retriever and abstains; there is deliberately no silent fallback to the
un-reranked list. Only transient failures are retried (exponential backoff,
bounded by ``max_retries``), mirroring the embedding client.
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


class TEIRerankClient:
    """Sync-core, async-face TEI ``/rerank`` client with bounded retries.

    Construction is pure configuration; the first network call happens on the
    first ``rerank``/``info``/``health`` call. The wire contract is pinned to
    the verified TEI 1.9.3 response shape, and every response is validated
    before any score reaches the reranking stage.
    """

    def __init__(self, base_url: str, *, max_retries: int = 3, timeout: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._timeout = timeout

    def _request(self, method: str, path: str, payload: object | None) -> object:
        """One bounded-retry HTTP request; typed failures on exhaustion."""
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
                    return json.loads(response.read().decode("utf-8"))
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
        """Return one finite raw score per input text, in input order."""
        if not texts:
            return ()
        payload = {"query": query, "texts": list(texts), "top_n": len(texts)}
        response = await asyncio.to_thread(self._request, "POST", _RERANK_PATH, payload)
        return _parse_rerank_response(response, len(texts))

    def info(self) -> dict[str, object]:
        """TEI ``/info`` payload (model identity/readiness); typed failures."""
        result = self._request("GET", _INFO_PATH, None)
        if not isinstance(result, dict):
            raise RetrievalUnavailable("reranking service /info returned an unexpected shape")
        return result

    def health(self) -> dict[str, object]:
        """TEI ``/health`` payload (raises RetrievalUnavailable when down)."""
        result = self._request("GET", _HEALTH_PATH, None)
        if not isinstance(result, dict):
            raise RetrievalUnavailable("reranking service /health returned an unexpected shape")
        return result


def _parse_rerank_response(payload: object, expected: int) -> tuple[float, ...]:
    """Validate and reorder a TEI rerank response into input order.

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
    client: TEIRerankClient,
    expected_model_id: str,
    expected_revision: str,
) -> dict[str, str]:
    """Verify the live service serves the pinned model at the pinned revision.

    Returns the observed ``model_id``/``model_sha`` for evidence; raises
    :class:`RetrievalUnavailable` when the service identity disagrees with
    the pin, so a drifted reranker never silently reranks with a different
    model than the profile fingerprints.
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
