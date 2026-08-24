"""ApplicationRuntime resource-ownership and lifecycle contract tests.

The runtime accepts an optional *borrowed* :class:`AnswerGenerator` (never a
provider client) and closes only the adapter-owned generator it created
through ``create_owned_generator``; a borrowed generator's client is never
closed here.
"""

import pytest

pytest.importorskip("openai")  # optional generation-openai group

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
async def test_startup_rejects_openai_without_key() -> None:
    runtime = ApplicationRuntime(Settings(generator="openai", openai_api_key=None))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await runtime.start()



