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
    MigrationMap,
    MigrationMapEntry,
    SourceSpan,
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


def test_unavailable_fields_serialize_explicitly_as_null() -> None:
    chunk = make_chunk()
    # Canonical-field acceptance (merged from the former acceptance test):
    # the canonical record parses and the null-default fields stay null.
    assert chunk.chunk_id == "a" * 24
    assert chunk.product is Product.LIPITOR
    assert chunk.token_count == 2
    payload = json.loads(chunk.model_dump_json())
    assert payload["embedding_model"] is None
    assert payload["embedding_fingerprint"] is None
    assert payload["source_span"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_sha256", "short"),
        ("source_sha256", "z" * 63),
        ("source_revision", "short"),
        ("content_sha256", "z" * 63),
        ("chunk_id", "short"),
        ("chunk_id", "z" * 23),
    ],
)
def test_invalid_hash_or_id_lengths_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_chunk(**{field: value})


def test_empty_authority_text_rejected() -> None:
    with pytest.raises(ValidationError):
        make_chunk(text="", contextualized="Storage information.")


def test_negative_token_count_rejected() -> None:
    with pytest.raises(ValidationError):
        make_chunk(token_count=-1)


def test_source_span_range_validated() -> None:
    # A valid span round-trips through the wire shape (merged from the former
    # round-trip test); an inverted range is rejected.
    span = SourceSpan(page=2, start=4, end=10)
    chunk = make_chunk(source_span=span)
    assert chunk.source_span == span
    assert chunk.model_dump(mode="json")["source_span"] == {"page": 2, "start": 4, "end": 10}
    with pytest.raises(ValidationError):
        make_chunk(source_span={"page": 1, "start": 9, "end": 2})


def test_chunk_serialization_is_deterministic() -> None:
    chunk = make_chunk()
    first = json.dumps(chunk.model_dump(mode="json"), indent=2, sort_keys=True)
    second = json.dumps(chunk.model_dump(mode="json"), indent=2, sort_keys=True)
    assert first == second
    assert make_chunk().model_dump(mode="json") == chunk.model_dump(mode="json")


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


def test_manifest_fingerprint_lengths_enforced() -> None:
    payload = make_manifest_payload()
    payload["corpus_fingerprint"] = "short"
    with pytest.raises(ValidationError):
        CorpusManifest(**payload)


def test_manifest_accepts_valid_payload() -> None:
    manifest = CorpusManifest(**make_manifest_payload())
    assert isinstance(manifest.index_fingerprint, IndexFingerprint)
    assert manifest.products["lipitor"].chunk_count == 1


def test_migration_map_entry_requires_24_char_ids() -> None:
    with pytest.raises(ValidationError):
        MigrationMapEntry(
            legacy_row_id=0,
            old_evidence_id="x",
            new_chunk_id="y",
            product=Product.LIPITOR,
            source_revision="c" * 16,
        )


def test_migration_map_round_trips() -> None:
    mapping = MigrationMap(
        schema_version=SCHEMA_VERSION,
        product=Product.LIPITOR,
        entries=(
            MigrationMapEntry(
                legacy_row_id=0,
                old_evidence_id="a" * 24,
                new_chunk_id="b" * 24,
                product=Product.LIPITOR,
                source_revision="c" * 16,
            ),
        ),
    )
    payload = json.loads(mapping.model_dump_json())
    assert payload["product"] == "lipitor"
    assert payload["entries"][0]["legacy_row_id"] == 0


def _chunk_json_payload(**overrides: object) -> dict[str, object]:
    payload = make_chunk().model_dump(mode="json")
    payload.update(overrides)
    return payload


def test_strict_python_boundary_rejects_wire_shapes() -> None:
    # The wire format has no enum or tuple types: JSON strings/arrays parse
    # through model_validate_json, but direct Python validation of the same
    # shapes must be rejected (strict boundary, no coercion).
    payload = _chunk_json_payload()
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(payload)
    parsed = ChunkRecord.model_validate_json(json.dumps(payload))
    assert parsed.product is Product.LIPITOR
    assert parsed.heading_path == ("Storage",)
    assert parsed.page_numbers == (3,)


def test_strict_python_boundary_rejects_list_entries() -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "product": "lipitor",
        "entries": [
            {
                "legacy_row_id": 0,
                "old_evidence_id": "a" * 24,
                "new_chunk_id": "b" * 24,
                "product": "lipitor",
                "source_revision": "c" * 16,
            }
        ],
    }
    with pytest.raises(ValidationError):
        MigrationMap.model_validate(payload)
    parsed = MigrationMap.model_validate_json(json.dumps(payload))
    assert len(parsed.entries) == 1
    assert parsed.entries[0].old_evidence_id == "a" * 24
