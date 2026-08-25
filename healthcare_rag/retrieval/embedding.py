"""Embedding identity constants and the HTTP embedding client."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Protocol

from healthcare_rag.retrieval.fingerprints import validate_embedding_vector
from healthcare_rag.retrieval.indexing import WeaviateAuthError, WeaviateIndexError

# Pinned embedding identity (mirrors the operations pins: the ONNX export is
# derived once from this exact HF revision and served by TEI).
EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_MODEL_REVISION = "c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"
EMBEDDING_DIMENSION = 1024
# Observed pooling of the pinned TEI export (1_Pooling/config.json +
# live /info: "pooling": "last_token"), recorded so the manifest never
# mislabels the served model.
EMBEDDING_POOLING = "last_token"
EMBEDDING_INSTRUCTION: str | None = None
EMBEDDED_FIELD = "contextualized"

_EMBED_PATH = "/embed"
_INFO_PATH = "/info"
_HEALTH_PATH = "/health"


class EmbeddingServiceError(WeaviateIndexError):
    """The embedding service is unreachable or returned an invalid response."""


class EmbeddingDimensionError(EmbeddingServiceError):
    """The embedding service returned vectors with the wrong dimension."""


class TEIEmbedder:
    """Sync TEI OpenAI-compatible ``/embed`` client with bounded retries."""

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
                    body = response.read().decode("utf-8")
                    if not body.strip():
                        return None
                    return json.loads(body)
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                if error.code in (401, 403):
                    raise WeaviateAuthError(
                        f"embedding service rejected credentials ({error.code})"
                    ) from error
                raise EmbeddingServiceError(
                    f"embedding service returned status {error.code}"
                ) from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise EmbeddingServiceError("embedding service is unreachable") from (
                    last_error or error
                )
        raise EmbeddingServiceError("embedding service is unreachable") from last_error

    def health(self) -> dict[str, object]:
        """``GET /health`` readiness: a 200 status alone is healthy."""
        result = self._request("GET", _HEALTH_PATH, None)
        if result is None:
            return {}
        if not isinstance(result, dict):
            raise EmbeddingServiceError("embedding service /health returned an unexpected shape")
        return result

    def info(self) -> dict[str, object]:
        """``GET /info`` payload (model identity/readiness)."""
        result = self._request("GET", _INFO_PATH, None)
        if result is None:
            raise EmbeddingServiceError("embedding service /info returned an empty body")
        if not isinstance(result, dict):
            raise EmbeddingServiceError("embedding service /info returned an unexpected shape")
        return result

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Embed ``texts`` in input order with exact-dimension verification."""
        if not texts:
            return ()
        result = self._request("POST", _EMBED_PATH, {"inputs": list(texts)})
        if result is None:
            raise EmbeddingServiceError("embedding service returned an empty response")
        if not isinstance(result, list) or len(result) != len(texts):
            raise EmbeddingServiceError("embedding service returned an unexpected response shape")
        vectors: list[tuple[float, ...]] = []
        for index, raw in enumerate(result):
            if not isinstance(raw, list):
                raise EmbeddingServiceError("embedding service returned a malformed vector")
            try:
                vectors.append(
                    validate_embedding_vector(
                        raw,
                        dimension=EMBEDDING_DIMENSION,
                        normalize_embeddings=True,
                    )
                )
            except ValueError as error:
                if f"expected {EMBEDDING_DIMENSION}" in str(error):
                    raise EmbeddingDimensionError(
                        f"embedding dimension mismatch at input {index}"
                    ) from error
                raise EmbeddingServiceError(
                    f"embedding service returned an invalid vector at input {index}"
                ) from error
        return tuple(vectors)


class SyncEmbedder(Protocol):
    """Minimal synchronous embedding boundary used by the hybrid adapter."""

    def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]: ...


class TEIEmbeddingClient:
    """Async ``EmbeddingClient`` protocol implementation over the TEI embedder."""

    def __init__(self, embedder: SyncEmbedder) -> None:
        self._embedder = embedder

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        """Return one finite, normalized vector per input text, in order."""
        return await asyncio.to_thread(self._embedder.embed, texts)


__all__ = [
    "EMBEDDED_FIELD",
    "EMBEDDING_DIMENSION",
    "EMBEDDING_INSTRUCTION",
    "EMBEDDING_MODEL_ID",
    "EMBEDDING_MODEL_REVISION",
    "EMBEDDING_POOLING",
    "EmbeddingDimensionError",
    "EmbeddingServiceError",
    "SyncEmbedder",
    "TEIEmbedder",
    "TEIEmbeddingClient",
]
