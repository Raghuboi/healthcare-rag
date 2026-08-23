"""F015 bounded transient retries with jitter (adapter failure contracts).

The retry helper retries ONLY declared transient failure types, with
bounded jittered backoff, and never retries what a retry cannot fix
(dimension mismatches, schema/auth failures, malformed outputs).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from healthcare_rag.adapters.retrieval.weaviate import _retry_transient
from healthcare_rag.ingestion.weaviate_index import (
    EmbeddingDimensionError,
    EmbeddingServiceError,
    WeaviateAuthError,
    WeaviateUnavailableError,
)


class _Exploding:
    """Callable that fails ``failures`` times with ``error``, then returns."""

    def __init__(self, failures: int, error: Exception, result: str = "ok") -> None:
        self.failures = failures
        self.error = error
        self.result = result
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return self.result


async def _run(
    operation: Callable[[], Awaitable[str]],
    *,
    attempts: int = 3,
    transient: type[Exception] | tuple[type[Exception], ...] = WeaviateUnavailableError,
    never_retry: Callable[[Exception], bool] | None = None,
) -> str:
    return await _retry_transient(
        operation=operation,
        attempts=attempts,
        base_delay=0.01,
        max_delay=0.05,
        transient=transient,
        never_retry=never_retry,
    )


@pytest.mark.asyncio
async def test_first_attempt_success_is_not_retried() -> None:
    operation = _Exploding(0, WeaviateUnavailableError("down"))
    assert await _run(operation) == "ok"
    assert operation.calls == 1


@pytest.mark.asyncio
async def test_transient_failure_is_retried_with_jitter_until_success() -> None:
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _captured_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    asyncio.sleep = _captured_sleep  # type: ignore[assignment]
    try:
        operation = _Exploding(2, WeaviateUnavailableError("transient"))
        assert await _run(operation) == "ok"
    finally:
        asyncio.sleep = real_sleep  # type: ignore[assignment]
    assert operation.calls == 3
    # Every jittered delay is bounded by the exponential cap (0.01, 0.02).
    assert len(sleeps) == 2
    assert all(0.0 <= delay <= cap for delay, cap in zip(sleeps, (0.01, 0.02), strict=True))


@pytest.mark.asyncio
async def test_transient_exhaustion_raises_last_error() -> None:
    operation = _Exploding(5, WeaviateUnavailableError("still down"))
    with pytest.raises(WeaviateUnavailableError, match="still down"):
        await _run(operation, attempts=3)
    assert operation.calls == 3  # bounded: one attempt plus two retries


@pytest.mark.asyncio
async def test_non_transient_failure_is_never_retried() -> None:
    operation = _Exploding(5, WeaviateAuthError("credentials rejected"))
    with pytest.raises(WeaviateAuthError):
        await _run(operation, attempts=3)
    assert operation.calls == 1


@pytest.mark.asyncio
async def test_never_retry_rejects_dimension_mismatch_immediately() -> None:
    operation = _Exploding(5, EmbeddingDimensionError("dimension mismatch"))
    with pytest.raises(EmbeddingDimensionError):
        await _run(
            operation,
            attempts=3,
            transient=EmbeddingServiceError,
            never_retry=lambda error: isinstance(error, EmbeddingDimensionError),
        )
    assert operation.calls == 1


@pytest.mark.asyncio
async def test_embedding_transient_failure_is_retried() -> None:
    operation = _Exploding(2, EmbeddingServiceError("embedding service unreachable"))
    assert (
        await _run(
            operation,
            attempts=3,
            transient=EmbeddingServiceError,
            never_retry=lambda error: isinstance(error, EmbeddingDimensionError),
        )
        == "ok"
    )
    assert operation.calls == 3


@pytest.mark.asyncio
async def test_unexpected_defects_propagate_without_retry() -> None:
    operation = _Exploding(5, RuntimeError("defect"))
    with pytest.raises(RuntimeError, match="defect"):
        await _run(operation, attempts=3)
    assert operation.calls == 1
