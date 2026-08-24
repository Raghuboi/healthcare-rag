"""Canonical model contract tests: strict validation and deterministic serialization."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.models import (
    SCHEMA_VERSION,
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusManifest,
    CorpusSource,
    IndexFingerprint,
)


def make_chunk(**overrides: object) -> ChunkRecord:
    """A valid canonical chunk with synthetic content; override any field."""
    defaults: dict[str, object] = {
        "chunk_id": "a" * 24,
        "schema_version": SCHEMA_VERSION,
        "product": Product.LIPITOR,
        "source_sha256": "b" * 64,
        "source_revision": "c" * 16,
        "content_sha256": "d" * 64,
        "parser_fingerprint": "docling-2",
        "chunker_fingerprint": "hybrid-1",
        "heading_path": ("Storage",),
        "page_numbers": (3,),
        "text": "Storage information.",
        "contextualized": "Storage information.",
        "token_count": 2,
    }
    return ChunkRecord(**{**defaults, **overrides})


def make_manifest_payload() -> dict[str, object]:
    """A structurally valid manifest payload (may be overridden per test)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "corpus_fingerprint": "g" * 64,
        "index_fingerprint": {
            "schema_version": SCHEMA_VERSION,
            "parser_fingerprint": "docling-2",
            "chunker_fingerprint": "hybrid-1",
            "embedding_model": None,
            "chunk_target": 512,
            "chunk_overlap": 64,
            "digest": "h" * 64,
        },
        "products": {
            "lipitor": {
                "file": "chunks_lipitor.json",
                "source_sha256": "b" * 64,
                "source_revision": "c" * 16,
                "chunk_count": 1,
                "parser_fingerprint": "docling-2",
                "chunker_fingerprint": "hybrid-1",
            }
        },
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_sha256", "short"),
        ("source_sha256", "z" * 63),
        ("chunk_id", "short"),
        ("chunk_id", "z" * 23),
    ],
)
def test_invalid_hash_or_id_lengths_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_chunk(**{field: value})


def test_chunk_serialization_is_deterministic() -> None:
    assert make_chunk().model_dump(mode="json") == make_chunk().model_dump(mode="json")


def test_canonical_corpus_file_envelope_validates() -> None:
    envelope = CanonicalCorpusFile(
        schema_version=SCHEMA_VERSION,
        product=Product.LIPITOR,
        source=CorpusSource(filename="lipitor.pdf", sha256="e" * 64, revision="f" * 16),
        parser_fingerprint="docling-2",
        chunker_fingerprint="hybrid-1",
        index_fingerprint=IndexFingerprint(
            schema_version=SCHEMA_VERSION,
            parser_fingerprint="docling-2",
            chunker_fingerprint="hybrid-1",
            embedding_model=None,
            chunk_target=512,
            chunk_overlap=64,
            digest="h" * 64,
        ),
        chunks=(make_chunk(),),
    )
    payload = json.loads(envelope.model_dump_json())
    assert payload["product"] == "lipitor"
    assert len(payload["chunks"]) == 1


def test_manifest_rejects_unknown_product_key() -> None:
    payload = make_manifest_payload()
    payload["products"] = {
        "aspirin": {
            "file": "chunks_lipitor.json",
            "source_sha256": "b" * 64,
            "source_revision": "c" * 16,
            "chunk_count": 1,
            "parser_fingerprint": "docling-2",
            "chunker_fingerprint": "hybrid-1",
        }
    }
    with pytest.raises(ValidationError):
        CorpusManifest(**payload)


def _chunk_json_payload(**overrides: object) -> dict[str, object]:
    payload = make_chunk().model_dump(mode="json")
    payload.update(overrides)
    return payload


def test_strict_python_boundary_rejects_wire_shapes() -> None:
    payload = _chunk_json_payload()
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(payload)
    parsed = ChunkRecord.model_validate_json(json.dumps(payload))
    assert parsed.product is Product.LIPITOR
    assert parsed.heading_path == ("Storage",)
    assert parsed.page_numbers == (3,)
