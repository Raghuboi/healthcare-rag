"""Local retrieval and extractive generation integration tests."""

from pathlib import Path

import pytest

from healthcare_rag.adapters.generators import ExtractiveAnswerGenerator
from healthcare_rag.adapters.local_retriever import JsonMonographRetriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.models import Disposition, UserRequest
from healthcare_rag.safety.policy import SafetyPolicy


@pytest.mark.asyncio
async def test_bundled_corpus_answers_without_network() -> None:
    root = Path(__file__).parents[1]
    app = RagApplicationService(
        SafetyPolicy(),
        JsonMonographRetriever(root / "data", root / "docs"),
        ExtractiveAnswerGenerator(),
    )
    response = await app.answer(
        UserRequest(
            query="What adverse reactions are listed for Lipitor?",
            correlation_id="integration-test",
        )
    )
    assert response.disposition is Disposition.ANSWER
    assert response.evidence
    assert all(item.product.value == "lipitor" for item in response.evidence)
