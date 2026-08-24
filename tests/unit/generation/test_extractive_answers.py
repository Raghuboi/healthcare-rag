"""Extractive answer generator: bounded atomic claims with exact citations."""

from __future__ import annotations

import pytest

from healthcare_rag.adapters.generation.extractive import MAX_CLAIMS, ExtractiveAnswerGenerator
from healthcare_rag.application.errors import ModelOutputInvalid
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.validation.citations import support_answer


def _evidence(
    evidence_id: str,
    *,
    text: str = "Storage sentence. Another statement.",
    score: float = 1.0,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="revision",
        page_numbers=(3,),
        section="storage",
        text=text,
        score=score,
    )


@pytest.mark.asyncio
async def test_extractive_generator_quotes_up_to_three_atomic_sentences() -> None:
    items = (
        _evidence("evidence-0001", text="Store at room temperature. Keep the bottle closed."),
        _evidence("evidence-0002", text="Avoid freezing the tablets. Keep away from moisture."),
        _evidence("evidence-0003", text="Protect from light. Keep out of reach of children."),
        _evidence("evidence-0004", text="A fourth item that must be ignored."),
    )
    result = await ExtractiveAnswerGenerator().generate("storage temperature", items)
    assert len(result.claims) == MAX_CLAIMS  # bounded at three, never four
    assert [claim.citations[0].evidence_id for claim in result.claims] == [
        "evidence-0001",
        "evidence-0002",
        "evidence-0003",
    ]
    for claim in result.claims:
        quote = claim.citations[0].quote
        # Exact source sentence, no bridge prose: only the frame plus the quote.
        assert claim.text == f"The {Product.LIPITOR.value} monograph states: {quote}"


@pytest.mark.asyncio
async def test_extractive_generator_deduplicates_repeated_quotes() -> None:
    same = "Storage sentence. Another statement."
    items = (_evidence("evidence-0001", text=same), _evidence("evidence-0002", text=same))
    result = await ExtractiveAnswerGenerator().generate("storage", items)
    assert len(result.claims) == 1
    assert result.claims[0].citations[0].evidence_id == "evidence-0001"


@pytest.mark.asyncio
async def test_extractive_generator_keeps_top_ranked_selection_behavior() -> None:
    result = await ExtractiveAnswerGenerator().generate("storage", (_evidence("evidence-0001"),))
    assert result.claims[0].citations[0].quote == "Storage sentence."


@pytest.mark.asyncio
async def test_extractive_generator_rejects_empty_evidence() -> None:
    with pytest.raises(ModelOutputInvalid):
        await ExtractiveAnswerGenerator().generate("storage", ())


@pytest.mark.asyncio
async def test_extractive_multi_claim_output_passes_trusted_validation() -> None:
    items = (
        _evidence("evidence-0001", text="Store at room temperature. Keep the bottle closed."),
        _evidence("evidence-0002", text="Avoid freezing the tablets. Keep away from moisture."),
        _evidence("evidence-0003", text="Protect from light. Keep out of reach of children."),
    )
    generated = await ExtractiveAnswerGenerator().generate("storage", items)
    supported = support_answer(generated, items)
    assert supported is not None
    assert len(supported.claims) == 3
    assert all(len(claim.citations) == 1 for claim in supported.claims)
