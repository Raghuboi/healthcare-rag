"""Generator adapter tests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from healthcare_rag.adapters.generators import ExtractiveAnswerGenerator, OpenAIAnswerGenerator
from healthcare_rag.application.errors import GenerationFailure
from healthcare_rag.domain.models import Citation, Claim, Evidence, GeneratedAnswer, Product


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
async def test_extractive_generator_uses_only_top_ranked_evidence() -> None:
    lower_ranked = evidence().model_copy(update={"evidence_id": "evidence-ijklmnop", "score": 0.5})
    result = await ExtractiveAnswerGenerator().generate("storage", (evidence(), lower_ranked))
    assert len(result.claims) == 1
    assert result.claims[0].citations[0].evidence_id == "evidence-abcdefgh"


@pytest.mark.asyncio
async def test_extractive_generator_rejects_empty_evidence() -> None:
    with pytest.raises(GenerationFailure):
        await ExtractiveAnswerGenerator().generate("storage", ())


@pytest.mark.asyncio
async def test_openai_generator_returns_parsed_answer() -> None:
    parsed = GeneratedAnswer(
        claims=(
            Claim(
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
    with pytest.raises(GenerationFailure, match="no structured answer"):
        await OpenAIAnswerGenerator(client).generate("storage", (evidence(),))


@pytest.mark.asyncio
async def test_openai_generator_translates_provider_failure() -> None:
    parse = AsyncMock(side_effect=RuntimeError("provider details"))
    client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    )
    with pytest.raises(GenerationFailure, match="generation failed"):
        await OpenAIAnswerGenerator(client).generate("storage", (evidence(),))
