"""Split generator adapter tests.

``adapters/generation/extractive.py`` and ``adapters/generation/openai.py``
both satisfy the :class:`AnswerGenerator` port contract, return typed
untrusted :class:`GeneratedAnswer` content, and never leak provider SDK types
outside the OpenAI adapter.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("openai")  # optional generation-openai group

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.generation.openai import OpenAIAnswerGenerator
from healthcare_rag.application.errors import ModelOutputInvalid
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.validation.citations import support_answer


def evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.LIPITOR,
        source_revision="revision",
        text="Storage sentence. Another statement.",
        score=1.0,
    )


@pytest.mark.asyncio
async def test_extractive_generator_uses_exact_source_sentence() -> None:
    result = await ExtractiveAnswerGenerator().generate("storage", (evidence(),))
    assert result.claims[0].citations[0].quote == "Storage sentence."


@pytest.mark.asyncio
async def test_extractive_generator_prefers_top_ranked_evidence_with_bounded_claims() -> None:
    lower_ranked = evidence().model_copy(update={"evidence_id": "evidence-ijklmnop", "score": 0.5})
    result = await ExtractiveAnswerGenerator().generate("storage", (evidence(), lower_ranked))
    # Up to three atomic claims, one per distinct evidence item; the top
    # ranked item always leads the claims.
    assert len(result.claims) == 2
    assert result.claims[0].citations[0].evidence_id == "evidence-abcdefgh"
    assert result.claims[1].citations[0].evidence_id == "evidence-ijklmnop"


@pytest.mark.asyncio
async def test_extractive_generator_rejects_empty_evidence() -> None:
    with pytest.raises(ModelOutputInvalid):
        await ExtractiveAnswerGenerator().generate("storage", ())


@pytest.mark.asyncio
async def test_openai_generator_returns_parsed_answer() -> None:
    parsed = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Claim",
                citations=(Citation(evidence_id="evidence-abcdefgh", quote="Storage sentence."),),
            ),
        )
    )
    parse = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
        )
    )
    client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    )
    result = await OpenAIAnswerGenerator(client, "model").generate("storage", (evidence(),))
    assert result == parsed


@pytest.mark.asyncio
async def test_openai_generator_rejects_missing_parse() -> None:
    parse = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))]
        )
    )
    client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    )
    with pytest.raises(ModelOutputInvalid, match="no structured answer"):
        await OpenAIAnswerGenerator(client).generate("storage", (evidence(),))


@pytest.mark.asyncio
async def test_openai_generator_propagates_unexpected_defects() -> None:
    parse = AsyncMock(side_effect=RuntimeError("provider details"))
    client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    )
    with pytest.raises(RuntimeError, match="provider details"):
        await OpenAIAnswerGenerator(client).generate("storage", (evidence(),))


@pytest.mark.asyncio
async def test_extractive_output_passes_trusted_validation() -> None:
    """The default extractive path must survive deterministic validation end to end."""
    item = evidence()
    generated = await ExtractiveAnswerGenerator().generate("storage", (item,))
    supported = support_answer(generated, (item,))
    assert supported is not None
    assert supported.claims[0].citations[0].quote == "Storage sentence."


@pytest.mark.asyncio
async def test_create_owned_generator_owns_the_client_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from healthcare_rag.adapters.generation import openai as openai_adapter

    class _FakeClient:
        def __init__(self) -> None:
            self.closes = 0

        async def close(self) -> None:
            self.closes += 1

    fake = _FakeClient()
    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", lambda **_kwargs: fake)
    owned = openai_adapter.create_owned_generator("test-key", "test-model")
    assert isinstance(owned, openai_adapter.OwnedOpenAIGenerator)
    assert isinstance(owned.generator, OpenAIAnswerGenerator)
    await owned.close()
    assert fake.closes == 1
