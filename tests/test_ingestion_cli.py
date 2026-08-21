"""Ingestion CLI tests."""

import json
from pathlib import Path

from healthcare_rag.domain.models import Product
from healthcare_rag.ingestion.cli import migrate


def test_migration_writes_stable_envelope(tmp_path: Path) -> None:
    input_path = tmp_path / "chunks.json"
    source_path = tmp_path / "source.pdf"
    first_output = tmp_path / "first.json"
    second_output = tmp_path / "second.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "text": "Storage information.",
                    "contextualized": "Storage information.",
                    "page_numbers": [3],
                }
            ]
        )
    )
    source_path.write_bytes(b"source")
    first_count = migrate(input_path, source_path, first_output, Product.LIPITOR, "model", 512, 64)
    second_count = migrate(
        input_path, source_path, second_output, Product.LIPITOR, "model", 512, 64
    )
    assert first_count == second_count == 1
    assert first_output.read_bytes() == second_output.read_bytes()
    envelope = json.loads(first_output.read_text())
    assert len(envelope["chunks"][0]["chunk_id"]) == 24
    assert len(envelope["index_fingerprint"]["digest"]) == 64
