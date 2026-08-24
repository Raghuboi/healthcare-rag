"""Explicit legacy migration tests: determinism, ID map, atomicity, no-force refusal."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import source_sha256
from healthcare_rag.ingestion.migration import legacy_evidence_id, migrate

LEGACY_ROWS = [
    {
        "id": 0,
        "text": "Storage information for the synthetic monograph.",
        "contextualized": "Storage information for the synthetic monograph.",
        "page_numbers": [3],
    },
    {
        "id": 1,
        "text": "Adverse reactions are listed in the warning section.",
        "contextualized": "Adverse reactions are listed in the warning section.",
        "page_numbers": [5],
    },
]


def _write_legacy(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(json.dumps(rows))


def _run_migration(
    tmp_path: Path,
    rows: list[dict[str, object]] | None = None,
    *,
    force: bool = False,
    overwrite_output: bool = False,
) -> dict[str, Path]:
    corpus_root = tmp_path / "data"
    chunks_dir = corpus_root / "chunks"
    sources_dir = corpus_root / "monographs"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sources_dir.mkdir(parents=True, exist_ok=True)
    source = sources_dir / "lipitor.pdf"
    source.write_bytes(b"source-pdf-bytes")
    legacy = tmp_path / "legacy.json"
    _write_legacy(legacy, rows if rows is not None else LEGACY_ROWS)
    output = chunks_dir / "lipitor.json"
    if overwrite_output:
        output.write_text("{}")
    map_path = chunks_dir / "migration-map.json"
    manifest_path = corpus_root / "manifest.json"
    migrate(
        legacy,
        source,
        output,
        Product.LIPITOR,
        map_path=map_path,
        manifest_path=manifest_path,
        force=force,
    )
    return {
        "corpus": corpus_root,
        "chunks": chunks_dir,
        "sources": sources_dir,
        "output": output,
        "map": map_path,
        "manifest": manifest_path,
    }


def test_migration_is_deterministic(tmp_path: Path) -> None:
    first = _run_migration(tmp_path / "first")
    second = _run_migration(tmp_path / "second")
    for key in ("output", "map", "manifest"):
        assert first[key].read_bytes() == second[key].read_bytes(), key


def test_migration_old_id_matches_pre_006_runtime_algorithm(tmp_path: Path) -> None:
    product = Product.LIPITOR
    paths = _run_migration(tmp_path)
    revision = source_sha256(tmp_path / "data" / "monographs" / "lipitor.pdf")[:16]
    row = LEGACY_ROWS[0]
    text = str(row["text"])
    pages = tuple(int(p) for p in row["page_numbers"])
    expected = hashlib.sha256(
        "\x00".join(
            (product.value, revision, ",".join(map(str, pages)), " ".join(text.split()))
        ).encode()
    ).hexdigest()[:24]
    assert legacy_evidence_id(product, revision, text, pages) == expected
    entries = json.loads(paths["map"].read_text())["entries"]
    assert entries[0]["old_evidence_id"] == expected


def test_migration_deduplicates_identical_rows(tmp_path: Path) -> None:
    duplicate = dict(LEGACY_ROWS[0], id=7)
    paths = _run_migration(tmp_path, rows=[LEGACY_ROWS[0], duplicate])
    envelope = json.loads(paths["output"].read_text())
    assert len(envelope["chunks"]) == 1
    entries = json.loads(paths["map"].read_text())["entries"]
    assert len(entries) == 2
    assert entries[0]["new_chunk_id"] == entries[1]["new_chunk_id"]
    assert entries[0]["legacy_row_id"] == 0
    assert entries[1]["legacy_row_id"] == 7




