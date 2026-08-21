"""Local retrieval and extractive generation integration tests."""

import json
from pathlib import Path

import pytest

from healthcare_rag.adapters.generators import ExtractiveAnswerGenerator
from healthcare_rag.adapters.local_retriever import JsonMonographRetriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.models import Disposition, Product, UserRequest
from healthcare_rag.ingestion.cli import migrate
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


@pytest.mark.asyncio
async def test_retriever_reads_canonical_migration_envelope(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    data_dir.mkdir()
    docs_dir.mkdir()
    legacy = tmp_path / "legacy.json"
    source = docs_dir / "lipitor.pdf"
    output = data_dir / "chunks_lipitor.json"
    legacy.write_text(
        json.dumps(
            [
                {
                    "text": "Storage information.",
                    "contextualized": "Storage information.",
                    "page_numbers": [3],
                }
            ]
        )
    )
    source.write_bytes(b"source")
    migrate(legacy, source, output, Product.LIPITOR, "model", 512, 64)
    envelope = json.loads(output.read_text())
    canonical_id = envelope["chunks"][0]["chunk_id"]

    evidence = await JsonMonographRetriever(data_dir, docs_dir).retrieve(
        "storage", (Product.LIPITOR,)
    )
    assert evidence[0].evidence_id == canonical_id
