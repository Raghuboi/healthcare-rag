"""Load, validate, and write the canonical corpus manifest.

Validation is fail-closed: any disagreement between canonical files, the
manifest, and the bundled source documents raises a typed error with a
content-free message. Legacy row shapes are rejected explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from healthcare_rag.domain.product_catalog import product_catalog
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    content_sha256,
    count_tokens,
    make_chunk_id,
    make_index_fingerprint,
    source_sha256,
)
from healthcare_rag.ingestion.models import (
    SCHEMA_VERSION,
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusManifest,
    IndexFingerprint,
    ProductManifestEntry,
)


class ManifestError(Exception):
    """A corpus manifest is missing, unreadable, or invalid."""


class CorpusValidationError(ManifestError):
    """Canonical corpus files disagree with the manifest or each other."""


def file_digest(path: Path) -> str:
    """SHA-256 of a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_corpus_fingerprint(file_hashes: Mapping[str, str]) -> str:
    """Deterministic corpus fingerprint over chunk-file basenames and hashes.

    The material uses the chunk file's basename (never its directory prefix)
    so the digest is stable across layout moves inside the corpus root and is
    pinned by the accepted eval baseline.
    """
    material = "\0".join(f"{name}:{digest}" for name, digest in sorted(file_hashes.items()))
    return hashlib.sha256(material.encode()).hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write bytes atomically (temp file + rename), leaving no partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def json_bytes(model: object) -> bytes:
    """Deterministic sorted-key JSON bytes for a pydantic model."""
    from pydantic import BaseModel

    if not isinstance(model, BaseModel):
        raise TypeError("json_bytes requires a pydantic model")
    return (
        json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )


def load_manifest(path: Path) -> CorpusManifest:
    """Load and strictly validate a corpus manifest; typed failure otherwise.

    Wire files are parsed with ``model_validate_json`` so valid JSON strings
    and arrays (the wire shapes for enums and tuples) parse while direct
    Python coercion stays rejected.
    """
    try:
        raw = path.read_text(encoding="utf-8")
        json.loads(raw)
    except OSError as error:
        raise ManifestError(f"corpus manifest is unreadable: {path.name}") from error
    except json.JSONDecodeError as error:
        raise ManifestError(f"corpus manifest is not valid JSON: {path.name}") from error
    try:
        return CorpusManifest.model_validate_json(raw)
    except ValidationError as error:
        raise ManifestError(f"corpus manifest failed schema validation: {path.name}") from error


def validate_corpus(
    manifest: CorpusManifest,
    data_dir: Path,
    docs_dir: Path,
    *,
    expected_index_fingerprint: IndexFingerprint | None = None,
) -> tuple[ChunkRecord, ...]:
    """Validate every canonical file, its source document, and the fingerprints.

    ``data_dir`` is the corpus ROOT: it contains ``manifest.json`` and the
    ``chunks`` directory, while ``docs_dir`` holds the source documents.  A
    canonical chunk file lives at ``data_dir / <entry.file>`` where the entry
    file is a ``chunks/<name>`` relative path.

    Returns the validated records; any inconsistency raises
    :class:`CorpusValidationError`. Legacy row shapes are rejected. The
    manifest must cover every catalog product: a partial manifest is an
    incomplete corpus, not a valid one.
    """
    known = {entry.product_id.value for entry in product_catalog()}
    missing_products = sorted(known - set(manifest.products))
    if missing_products:
        raise CorpusValidationError(
            f"manifest is missing product entries: {', '.join(missing_products)}"
        )
    records: list[ChunkRecord] = []
    seen_ids: set[str] = set()
    chunks_dir = data_dir / "chunks"
    manifest_files = {Path(entry.file).name for entry in manifest.products.values()}
    for extra in sorted(chunks_dir.glob("*.json")):
        if extra.name == "migration-map.json" or extra.name.startswith("migration-map-"):
            continue
        if extra.name not in manifest_files:
            raise CorpusValidationError(f"unexpected canonical corpus file: {extra.name}")
    for product_value in sorted(manifest.products):
        entry = manifest.products[product_value]
        product_records = _validate_canonical_file(
            data_dir / entry.file, entry, Product(product_value), docs_dir, manifest
        )
        for record in product_records:
            if record.chunk_id in seen_ids:
                raise CorpusValidationError("duplicate chunk ids in canonical corpus")
            seen_ids.add(record.chunk_id)
        records.extend(product_records)
    _validate_corpus_fingerprint(manifest, data_dir)
    _validate_index_fingerprint(manifest, expected_index_fingerprint)
    return tuple(records)


def _validate_canonical_file(
    path: Path,
    entry: ProductManifestEntry,
    product: Product,
    docs_dir: Path,
    manifest: CorpusManifest,
) -> tuple[ChunkRecord, ...]:
    """Validate one canonical envelope and return its immutable records."""
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except OSError as error:
        raise CorpusValidationError(f"canonical corpus file is unreadable: {path.name}") from error
    except json.JSONDecodeError as error:
        raise CorpusValidationError(
            f"canonical corpus file is not valid JSON: {path.name}"
        ) from error
    if isinstance(payload, list):
        raise CorpusValidationError(
            f"legacy corpus rows are not accepted in {path.name}; run the migration command"
        )
    try:
        envelope = CanonicalCorpusFile.model_validate_json(raw)
    except ValidationError as error:
        raise CorpusValidationError(
            f"canonical corpus envelope failed validation: {path.name}"
        ) from error
    if envelope.product is not product:
        raise CorpusValidationError("canonical file product does not match manifest")
    if envelope.index_fingerprint != manifest.index_fingerprint:
        raise CorpusValidationError("canonical index fingerprint does not match manifest")
    if envelope.source.sha256 != entry.source_sha256:
        raise CorpusValidationError("canonical source hash does not match manifest")
    if envelope.source.revision != entry.source_revision:
        raise CorpusValidationError("canonical source revision does not match manifest")
    if (
        envelope.parser_fingerprint != entry.parser_fingerprint
        or envelope.chunker_fingerprint != entry.chunker_fingerprint
    ):
        raise CorpusValidationError("canonical fingerprints do not match manifest")
    if len(envelope.chunks) != entry.chunk_count:
        raise CorpusValidationError(f"canonical chunk count mismatch for {path.name}")
    _validate_source_document(docs_dir, envelope)
    for record in envelope.chunks:
        if content_sha256(record.text) != record.content_sha256:
            raise CorpusValidationError("chunk content hash does not match its text")
        if record.token_count != count_tokens(record.contextualized):
            raise CorpusValidationError("chunk token count does not match its retrieval text")
        if record.source_sha256 != entry.source_sha256:
            raise CorpusValidationError("chunk source hash does not match manifest")
        recomputed = make_chunk_id(
            record.source_sha256, record.product, record.heading_path, record.text
        )
        if recomputed != record.chunk_id:
            raise CorpusValidationError("canonical chunk id does not match its content")
    return envelope.chunks


def _validate_source_document(docs_dir: Path, envelope: CanonicalCorpusFile) -> None:
    """Verify the source document exists and matches the envelope hash."""
    pdf_path = docs_dir / envelope.source.filename
    try:
        actual = source_sha256(pdf_path)
    except OSError as error:
        raise CorpusValidationError(
            f"source document is missing: {envelope.source.filename}"
        ) from error
    if actual != envelope.source.sha256:
        raise CorpusValidationError("source document hash does not match manifest")


def _validate_corpus_fingerprint(manifest: CorpusManifest, data_dir: Path) -> None:
    """Recompute the corpus digest from canonical file bytes and compare it.

    The material uses chunk-file basenames so the accepted digest stays
    stable when the canonical files move inside the corpus root.
    """
    file_hashes = {
        Path(entry.file).name: file_digest(data_dir / entry.file)
        for entry in manifest.products.values()
    }
    expected = compute_corpus_fingerprint(file_hashes)
    if expected != manifest.corpus_fingerprint:
        raise CorpusValidationError("canonical corpus fingerprint does not match manifest")


def _validate_index_fingerprint(
    manifest: CorpusManifest, expected: IndexFingerprint | None = None
) -> None:
    """Validate the accepted index digest or an explicit experiment fingerprint."""
    if expected is not None:
        if manifest.index_fingerprint != expected:
            raise CorpusValidationError("index fingerprint does not match experiment config")
        return
    expected = make_index_fingerprint(
        chunk_target=manifest.index_fingerprint.chunk_target,
        chunk_overlap=manifest.index_fingerprint.chunk_overlap,
        embedding_model=manifest.index_fingerprint.embedding_model,
    )
    if expected != manifest.index_fingerprint:
        raise CorpusValidationError("index fingerprint does not match configuration")


def write_corpus_manifest(
    corpus_root: Path,
    output_path: Path,
    index_fingerprint: IndexFingerprint,
) -> CorpusManifest:
    """Regenerate the manifest over every canonical file in the corpus root.

    Canonical chunk files are discovered under ``corpus_root/chunks``; each
    manifest entry records the ``chunks/<name>`` relative path.  Every
    canonical file must agree with the given index fingerprint; the manifest
    is written atomically and deterministically.
    """
    entries: dict[str, ProductManifestEntry] = {}
    file_hashes: dict[str, str] = {}
    chunks_dir = corpus_root / "chunks"
    canonical_paths = sorted(
        chunks_dir / entry.chunk_filename
        for entry in product_catalog()
        if (chunks_dir / entry.chunk_filename).is_file()
    )
    for canonical_path in canonical_paths:
        raw = canonical_path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if isinstance(payload, list):
            # A legacy array in the chunks directory has not been converted
            # yet; the operator's next migration step replaces it. It is
            # never included in the manifest and the runtime validator
            # rejects it.
            continue
        envelope = CanonicalCorpusFile.model_validate_json(raw)
        if envelope.index_fingerprint != index_fingerprint:
            raise CorpusValidationError(
                "canonical file index fingerprint disagrees with migration configuration"
            )
        product = envelope.product.value
        entries[product] = ProductManifestEntry(
            file=f"chunks/{canonical_path.name}",
            source_sha256=envelope.source.sha256,
            source_revision=envelope.source.revision,
            chunk_count=len(envelope.chunks),
            parser_fingerprint=envelope.parser_fingerprint,
            chunker_fingerprint=envelope.chunker_fingerprint,
        )
        file_hashes[canonical_path.name] = file_digest(canonical_path)
    if not entries:
        raise CorpusValidationError("no canonical corpus files found to manifest")
    manifest = CorpusManifest(
        schema_version=SCHEMA_VERSION,
        corpus_fingerprint=compute_corpus_fingerprint(file_hashes),
        index_fingerprint=index_fingerprint,
        products=entries,
    )
    atomic_write_bytes(output_path, json_bytes(manifest))
    return manifest
