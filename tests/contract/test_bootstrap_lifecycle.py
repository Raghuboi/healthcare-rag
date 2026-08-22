"""ApplicationRuntime resource-ownership and lifecycle contract tests (Plan 004/007 repair).

The runtime accepts an optional *borrowed* :class:`AnswerGenerator` (never a
provider client) and closes only the adapter-owned generator it created
through ``create_owned_generator``; a borrowed generator's client is never
closed here.
"""

import pytest

pytest.importorskip("openai")  # optional generation-openai group (Plan 012)

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.generation.openai import OpenAIAnswerGenerator
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings


class FakeClient:
    """Duck-typed AsyncOpenAI stand-in that records close() calls."""

    def __init__(self) -> None:
        self.closes = 0

    async def close(self) -> None:
        self.closes += 1


class FakeOwnedGenerator:
    """Adapter-owned wrapper stand-in: exposes ``.generator`` and records close()."""

    def __init__(self, generator: object) -> None:
        self.generator = generator
        self.closes = 0

    async def close(self) -> None:
        self.closes += 1


def _openai_settings() -> Settings:
    return Settings(generator="openai", openai_api_key="test-key", openai_model="test-model")


@pytest.mark.asyncio
async def test_borrowed_generator_is_never_closed() -> None:
    fake_client = FakeClient()
    borrowed = OpenAIAnswerGenerator(fake_client)
    async with ApplicationRuntime(_openai_settings(), generator=borrowed) as runtime:
        assert runtime.service._generator is borrowed
    assert fake_client.closes == 0


@pytest.mark.asyncio
async def test_runtime_owns_and_closes_the_generator_it_creates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeClient()
    owned = FakeOwnedGenerator(OpenAIAnswerGenerator(fake_client))
    monkeypatch.setattr(
        "healthcare_rag.bootstrap.create_owned_generator", lambda *_args, **_kwargs: owned
    )
    async with ApplicationRuntime(_openai_settings()) as runtime:
        assert runtime.service._generator is owned.generator
    assert owned.closes == 1
    assert fake_client.closes == 0  # the wrapper owns the client, not the runtime


@pytest.mark.asyncio
async def test_runtime_close_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    owned = FakeOwnedGenerator(OpenAIAnswerGenerator(FakeClient()))
    monkeypatch.setattr(
        "healthcare_rag.bootstrap.create_owned_generator", lambda *_args, **_kwargs: owned
    )
    runtime = ApplicationRuntime(_openai_settings())
    await runtime.start()
    await runtime.close()
    await runtime.close()
    assert owned.closes == 1
    with pytest.raises(RuntimeError, match="not been started"):
        _ = runtime.service
    with pytest.raises(RuntimeError, match="closed"):
        await runtime.start()


@pytest.mark.asyncio
async def test_extractive_runtime_creates_no_generator() -> None:
    async with ApplicationRuntime(Settings(generator="extractive")) as runtime:
        assert isinstance(runtime.service._generator, ExtractiveAnswerGenerator)
        assert runtime.service is runtime.service


@pytest.mark.asyncio
async def test_extractive_rejects_borrowed_generator() -> None:
    borrowed = OpenAIAnswerGenerator(FakeClient())
    with pytest.raises(ValueError, match="borrowed generator"):
        async with ApplicationRuntime(Settings(generator="extractive"), generator=borrowed):
            pass  # pragma: no cover - start() must raise before the body runs


@pytest.mark.asyncio
async def test_startup_rejects_openai_without_key() -> None:
    runtime = ApplicationRuntime(Settings(generator="openai", openai_api_key=None))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await runtime.start()


@pytest.mark.asyncio
async def test_runtime_exit_after_startup_failure_closes_nothing() -> None:
    runtime = ApplicationRuntime(Settings(generator="openai", openai_api_key=None))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await runtime.start()
    await runtime.close()


@pytest.mark.asyncio
async def test_start_closes_owned_generator_when_startup_fails_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned = FakeOwnedGenerator(OpenAIAnswerGenerator(FakeClient()))
    monkeypatch.setattr(
        "healthcare_rag.bootstrap.create_owned_generator", lambda *_args, **_kwargs: owned
    )

    def fail_service(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("late startup defect")

    monkeypatch.setattr("healthcare_rag.bootstrap.RagApplicationService", fail_service)
    with pytest.raises(RuntimeError, match="late startup defect"):
        await ApplicationRuntime(_openai_settings()).start()
    assert owned.closes == 1
