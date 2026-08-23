"""Canonical corpus, manifest, and migration-map contracts.

These models are the only runtime corpus format: legacy row shapes are never
accepted here. Fields whose source is not available (embedding provenance,
source spans) are represented explicitly as ``None`` instead of fabricated
values, per the strict schema. Pydantic ``strict`` rejects Python-level
coercion — a plain ``str`` is not a ``Product`` member and a ``list`` is not a
``tuple`` — so ``model_validate`` cannot smuggle legacy shapes in. The JSON
wire format has no enum or tuple types, so ``model_validate_json`` normalizes
JSON strings/arrays in ``json`` mode only; everything else rejects coercion
and unknown fields.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator

from healthcare_rag.domain.product_catalog import product_ids
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel

SCHEMA_VERSION: Literal["1"] = "1"

_WIRE_TUPLE_FIELDS = ("heading_path", "page_numbers", "chunks", "entries")


class CanonicalModel(StrictModel):
    """Strict canonical contract; only JSON wire parsing normalizes shapes.

    ``ValidationInfo.mode`` distinguishes wire parsing (``json``) from direct
    Python validation (``python``): JSON strings become ``Product`` members and
    JSON arrays become tuples only when the data arrived through
    ``model_validate_json`` / TypeAdapter JSON APIs. Direct Python validation
    of the same shapes fails, preserving the strict contract at the Python
    trust boundary.
    """

    @field_validator("product", mode="before", check_fields=False)
    @classmethod
    def _parse_wire_product(cls, value: object, info: ValidationInfo) -> object:
        """Convert JSON product strings while keeping Python-mode inputs strict."""
        if isinstance(value, str) and info.mode == "json":
            return Product(value)
        return value

    @field_validator(*_WIRE_TUPLE_FIELDS, mode="before", check_fields=False)
    @classmethod
    def _parse_wire_tuples(cls, value: object, info: ValidationInfo) -> object:
        """Convert JSON arrays to tuples without coercing Python-mode values."""
        if isinstance(value, list) and info.mode == "json":
            return tuple(value)
        return value


class SourceSpan(CanonicalModel):
    """A verified span in the source document, or ``None`` when unavailable."""

    page: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_range(self) -> SourceSpan:
        """Require a non-negative half-open source character range."""
        if self.start > self.end:
            raise ValueError("source span start must not exceed end")
        return self


class ChunkRecord(CanonicalModel):
    """One canonical chunk with stable identity and full provenance.

    ``embedding_model``, ``embedding_fingerprint``, and ``source_span`` are
    explicitly ``None`` when no embedding or span provenance exists; they are
    never fabricated.
    """

    chunk_id: str = Field(min_length=24, max_length=24)
    schema_version: Literal["1"] = SCHEMA_VERSION
    product: Product
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str = Field(min_length=16, max_length=16)
    content_sha256: str = Field(min_length=64, max_length=64)
    parser_fingerprint: str = Field(min_length=1)
    chunker_fingerprint: str = Field(min_length=1)
    embedding_model: str | None = None
    embedding_fingerprint: str | None = None
    source_span: SourceSpan | None = None
    heading_path: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    text: str = Field(min_length=1)
    contextualized: str = Field(min_length=1)
    token_count: int = Field(ge=0)


class IndexFingerprint(CanonicalModel):
    """Configuration fingerprint of the lexical index built from the corpus."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    parser_fingerprint: str
    chunker_fingerprint: str
    embedding_model: str | None = None
    chunk_target: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)
    digest: str = Field(min_length=64, max_length=64)


class CorpusSource(CanonicalModel):
    """The source document a canonical corpus file was extracted from."""

    filename: str
    sha256: str = Field(min_length=64, max_length=64)
    revision: str = Field(min_length=16, max_length=16)


class CanonicalCorpusFile(CanonicalModel):
    """The canonical envelope format for one product's chunk corpus."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    product: Product
    source: CorpusSource
    parser_fingerprint: str
    chunker_fingerprint: str
    index_fingerprint: IndexFingerprint
    chunks: tuple[ChunkRecord, ...]


class ProductManifestEntry(CanonicalModel):
    """Per-product record inside the corpus manifest."""

    file: str
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str = Field(min_length=16, max_length=16)
    chunk_count: int = Field(ge=0)
    parser_fingerprint: str
    chunker_fingerprint: str


class CorpusManifest(CanonicalModel):
    """Validated description of the whole canonical corpus and its index config."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    corpus_fingerprint: str = Field(min_length=64, max_length=64)
    index_fingerprint: IndexFingerprint
    products: dict[str, ProductManifestEntry]

    @model_validator(mode="after")
    def _validate_product_keys(self) -> CorpusManifest:
        """Require manifest keys to agree with the reviewed product catalog."""
        known = set(product_ids())
        unknown = sorted(set(self.products) - known)
        if unknown:
            raise ValueError(f"unknown product keys in manifest: {', '.join(unknown)}")
        return self


class MigrationMapEntry(CanonicalModel):
    """One legacy-row to canonical-chunk identity mapping."""

    legacy_row_id: int | None = None
    old_evidence_id: str = Field(min_length=24, max_length=24)
    new_chunk_id: str = Field(min_length=24, max_length=24)
    product: Product
    source_revision: str = Field(min_length=16, max_length=16)


class MigrationMap(CanonicalModel):
    """Deterministic old-to-new evidence identity map for one product."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    product: Product
    entries: tuple[MigrationMapEntry, ...]
