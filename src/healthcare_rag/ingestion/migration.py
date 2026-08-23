"""Explicit legacy-to-canonical migration with an old-to-new evidence ID map.

Migration is an explicit operator command: it never overwrites existing
outputs without ``force=True``, and identical input bytes plus configuration
produce identical output bytes for the envelope, the ID map, and the
regenerated manifest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    content_sha256,
    count_tokens,
    make_chunk_id,
    make_index_fingerprint,
    source_sha256,
)
from healthcare_rag.ingestion.manifest import (
    atomic_write_bytes,
    file_digest,
    json_bytes,
    write_corpus_manifest,
)
from healthcare_rag.ingestion.models import (
    SCHEMA_VERSION,
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusSource,
    MigrationMap,
    MigrationMapEntry,
)


@dataclass(frozen=True)
class MigrationResult:
    """Deterministic outcome of one product migration."""

    product: Product
    chunk_count: int
    map_count: int
    output_path: Path
    map_path: Path
    manifest_path: Path
    envelope_digest: str
    map_digest: str
    manifest_digest: str


def legacy_evidence_id(
    product: Product,
    source_revision: str,
    text: str,
    pages: tuple[int, ...],
) -> str:
    """Reproduce the pre-006 runtime evidence ID for the migration map only.

    This historical algorithm is reproduced so recorded citations can be
    mapped to canonical chunk IDs. It is migration-only and never used by the
    runtime.
    """
    material = "\0".join(
        (product.value, source_revision, ",".join(map(str, pages)), " ".join(text.split()))
    )
    return hashlib.sha256(material.encode()).hexdigest()[:24]


def convert_legacy_rows(
    rows: Sequence[Mapping[str, Any]],
    source_path: Path,
    product: Product,
) -> tuple[tuple[ChunkRecord, ...], tuple[MigrationMapEntry, ...]]:
    """Convert legacy rows into canonical records plus one map entry per row.

    Rows with empty authority or retrieval text are skipped. Identical rows
    (same canonical identity) are deduplicated into one canonical record while
    every row still receives a map entry.
    """
    source_hash = source_sha256(source_path)
    revision = source_hash[:16]
    records: list[ChunkRecord] = []
    entries: list[MigrationMapEntry] = []
    seen: set[str] = set()
    for row in rows:
        text = str(row.get("text", "")).strip()
        contextualized = str(row.get("contextualized", text)).strip()
        if not text or not contextualized:
            continue
        metadata = row.get("metadata")
        headings: tuple[str, ...] = ()
        if isinstance(metadata, dict) and isinstance(metadata.get("headings"), list):
            headings = tuple(str(item) for item in metadata["headings"])
        raw_pages = row.get("page_numbers")
        pages = tuple(int(page) for page in raw_pages) if isinstance(raw_pages, list) else ()
        chunk_id = make_chunk_id(source_hash, product, headings, text)
        legacy_row_id = row.get("id")
        entries.append(
            MigrationMapEntry(
                legacy_row_id=legacy_row_id if isinstance(legacy_row_id, int) else None,
                old_evidence_id=legacy_evidence_id(product, revision, text, pages),
                new_chunk_id=chunk_id,
                product=product,
                source_revision=revision,
            )
        )
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                schema_version=SCHEMA_VERSION,
                product=product,
                source_sha256=source_hash,
                source_revision=revision,
                content_sha256=content_sha256(text),
                parser_fingerprint=PARSER_VERSION,
                chunker_fingerprint=CHUNKER_VERSION,
                heading_path=headings,
                page_numbers=pages,
                text=text,
                contextualized=contextualized,
                token_count=count_tokens(contextualized),
            )
        )
    return tuple(records), tuple(entries)


def migrate(
    input_path: Path,
    source_path: Path,
    output_path: Path,
    product: Product,
    *,
    map_path: Path,
    manifest_path: Path,
    force: bool = False,
    chunk_target: int = 512,
    chunk_overlap: int = 64,
) -> MigrationResult:
    """Convert one legacy chunk file into a canonical envelope plus an ID map.

    Refuses to overwrite an existing envelope, map, or manifest unless
    ``force=True``. Writes are atomic and deterministic.
    """
    for candidate in (output_path, map_path, manifest_path):
        if candidate.exists() and not force:
            raise FileExistsError(
                f"refusing to overwrite {candidate.name}; pass --force to replace"
            )
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("chunk input must be a JSON array of legacy rows")
    # json.loads returns Any; the isinstance guard above establishes the list
    # shape at runtime, and convert_legacy_rows coerces/validates every row's
    # values (str/int coercion with fallbacks), so the cast is safe here.
    rows = cast(list[dict[str, Any]], payload)
    records, entries = convert_legacy_rows(rows, source_path, product)
    source_hash = source_sha256(source_path)
    fingerprint = make_index_fingerprint(chunk_target=chunk_target, chunk_overlap=chunk_overlap)
    envelope = CanonicalCorpusFile(
        schema_version=SCHEMA_VERSION,
        product=product,
        source=CorpusSource(
            filename=source_path.name,
            sha256=source_hash,
            revision=source_hash[:16],
        ),
        parser_fingerprint=PARSER_VERSION,
        chunker_fingerprint=CHUNKER_VERSION,
        index_fingerprint=fingerprint,
        chunks=records,
    )
    mapping = MigrationMap(
        schema_version=SCHEMA_VERSION,
        product=product,
        entries=entries,
    )
    envelope_bytes = json_bytes(envelope)
    map_bytes = json_bytes(mapping)
    # Transaction semantics: the envelope, the migration map, and the
    # regenerated manifest are one unit. Snapshot prior bytes (if any), then
    # on any normal failure restore previous artifacts byte for byte (under
    # force) or remove newly created ones, so a manifest failure can never
    # leave partial outputs behind. Each individual write stays atomic.
    prior: dict[Path, bytes | None] = {}
    for candidate in (output_path, map_path, manifest_path):
        prior[candidate] = candidate.read_bytes() if candidate.exists() else None
    try:
        atomic_write_bytes(output_path, envelope_bytes)
        atomic_write_bytes(map_path, map_bytes)
        # The manifest is regenerated over the corpus root that contains it
        # (the directory holding the manifest is the corpus root).
        write_corpus_manifest(manifest_path.parent, manifest_path, fingerprint)
    except Exception:
        for candidate, previous in prior.items():
            if previous is None:
                candidate.unlink(missing_ok=True)
            else:
                atomic_write_bytes(candidate, previous)
        raise
    return MigrationResult(
        product=product,
        chunk_count=len(records),
        map_count=len(entries),
        output_path=output_path,
        map_path=map_path,
        manifest_path=manifest_path,
        envelope_digest=hashlib.sha256(envelope_bytes).hexdigest(),
        map_digest=hashlib.sha256(map_bytes).hexdigest(),
        manifest_digest=file_digest(manifest_path),
    )
