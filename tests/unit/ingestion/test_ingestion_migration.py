"""Explicit legacy migration tests: determinism, ID map, atomicity, no-force refusal."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import make_chunk_id, source_sha256
from healthcare_rag.ingestion.manifest import (
    CorpusValidationError,
    load_manifest,
    validate_corpus,
)
from healthcare_rag.ingestion.migration import convert_legacy_rows, legacy_evidence_id, migrate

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
    corpus_root = tmp_path / "corpus"
    chunks_dir = corpus_root / "chunks"
    sources_dir = corpus_root / "sources"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sources_dir.mkdir(parents=True, exist_ok=True)
    source = sources_dir / "lipitor.pdf"
    source.write_bytes(b"source-pdf-bytes")
    legacy = tmp_path / "legacy.json"
    _write_legacy(legacy, rows if rows is not None else LEGACY_ROWS)
    output = chunks_dir / "chunks_lipitor.json"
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


def test_migration_produces_old_to_new_id_map(tmp_path: Path) -> None:
    paths = _run_migration(tmp_path)
    mapping = json.loads(paths["map"].read_text())
    assert mapping["product"] == "lipitor"
    entries = mapping["entries"]
    assert len(entries) == 2
    revision = source_sha256(Path(tmp_path / "corpus" / "sources" / "lipitor.pdf"))[:16]
    for entry, row in zip(entries, LEGACY_ROWS, strict=True):
        assert entry["legacy_row_id"] == row["id"]
        assert len(entry["old_evidence_id"]) == 24
        assert len(entry["new_chunk_id"]) == 24
        assert entry["new_chunk_id"] != entry["old_evidence_id"]
        assert entry["source_revision"] == revision


def test_migration_old_id_matches_pre_006_runtime_algorithm(tmp_path: Path) -> None:
    # Reproduce the historical runtime evidence ID formula independently and
    # assert the migration map uses exactly that value.
    product = Product.LIPITOR
    paths = _run_migration(tmp_path)
    revision = source_sha256(tmp_path / "corpus" / "sources" / "lipitor.pdf")[:16]
    row = LEGACY_ROWS[0]
    text = str(row["text"])
    pages = tuple(int(p) for p in row["page_numbers"])
    expected = hashlib.sha256(
        "\0".join(
            (product.value, revision, ",".join(map(str, pages)), " ".join(text.split()))
        ).encode()
    ).hexdigest()[:24]
    assert legacy_evidence_id(product, revision, text, pages) == expected
    entries = json.loads(paths["map"].read_text())["entries"]
    assert entries[0]["old_evidence_id"] == expected


def test_migration_new_id_is_canonical_chunk_id(tmp_path: Path) -> None:
    paths = _run_migration(tmp_path)
    envelope = json.loads(paths["output"].read_text())
    chunk = envelope["chunks"][0]
    source_hash = source_sha256(Path(tmp_path / "corpus" / "sources" / "lipitor.pdf"))
    expected = make_chunk_id(
        source_hash, Product.LIPITOR, tuple(chunk["heading_path"]), chunk["text"]
    )
    assert chunk["chunk_id"] == expected
    entries = json.loads(paths["map"].read_text())["entries"]
    assert entries[0]["new_chunk_id"] == expected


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


def test_migration_skips_empty_rows(tmp_path: Path) -> None:
    empty_row: dict[str, object] = {"text": "", "contextualized": ""}
    paths = _run_migration(tmp_path, rows=[LEGACY_ROWS[0], empty_row])
    envelope = json.loads(paths["output"].read_text())
    assert len(envelope["chunks"]) == 1
    entries = json.loads(paths["map"].read_text())["entries"]
    assert len(entries) == 1


def test_migration_refuses_overwrite_without_force(tmp_path: Path) -> None:
    _run_migration(tmp_path)
    with pytest.raises(FileExistsError, match="force"):
        _run_migration(tmp_path)


def test_migration_refuses_existing_output_without_force(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError, match="force"):
        _run_migration(tmp_path, overwrite_output=True)


def test_migration_force_overwrites(tmp_path: Path) -> None:
    first = _run_migration(tmp_path)
    first_output = first["output"].read_bytes()
    # A second forced run over identical input must still produce identical bytes.
    second = _run_migration(tmp_path, force=True)
    assert second["output"].read_bytes() == first_output


def test_migration_manifest_is_valid_and_validates(tmp_path: Path) -> None:
    paths = _run_migration(tmp_path)
    # Runtime validation requires the manifest to cover every catalog
    # product; migrate the second product into the same corpus root so the
    # regenerated manifest is complete.
    metformin_source = paths["sources"] / "metformin.pdf"
    metformin_source.write_bytes(b"source-pdf-bytes")
    metformin_legacy = tmp_path / "legacy-metformin.json"
    metformin_legacy.write_text(json.dumps(LEGACY_ROWS))
    migrate(
        metformin_legacy,
        metformin_source,
        paths["chunks"] / "chunks_metformin.json",
        Product.METFORMIN,
        map_path=paths["chunks"] / "migration-map-metformin.json",
        manifest_path=paths["manifest"],
        force=True,
    )
    luxturna_source = paths["sources"] / "luxturna.pdf"
    luxturna_source.write_bytes(b"source-pdf-bytes")
    luxturna_legacy = tmp_path / "legacy-luxturna.json"
    luxturna_legacy.write_text(json.dumps(LEGACY_ROWS))
    migrate(
        luxturna_legacy,
        luxturna_source,
        paths["chunks"] / "chunks_luxturna.json",
        Product.LUXTURNA,
        map_path=paths["chunks"] / "migration-map-luxturna.json",
        manifest_path=paths["manifest"],
        force=True,
    )
    manifest = load_manifest(paths["manifest"])
    records = validate_corpus(manifest, paths["corpus"], paths["sources"])
    assert len(records) == 6
    assert manifest.products["lipitor"].chunk_count == 2
    assert manifest.products["metformin"].chunk_count == 2
    assert manifest.products["luxturna"].chunk_count == 2


def test_migration_writes_no_partial_artifacts(tmp_path: Path) -> None:
    paths = _run_migration(tmp_path)
    leftovers = [p for p in paths["output"].parent.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_migration_manifest_failure_removes_partial_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reviewer reproduction: a manifest write failure used to leave the
    # envelope and migration map on disk. migrate() must roll back all three
    # outputs when the regenerated manifest cannot be written.
    import healthcare_rag.ingestion.migration as migration_module

    def boom(*_args: object, **_kwargs: object) -> None:
        raise CorpusValidationError("injected manifest failure")

    monkeypatch.setattr(migration_module, "write_corpus_manifest", boom)
    with pytest.raises(CorpusValidationError, match="injected"):
        _run_migration(tmp_path)
    corpus_root = tmp_path / "corpus"
    assert not corpus_root.joinpath("chunks", "chunks_lipitor.json").exists()
    assert not corpus_root.joinpath("chunks", "migration-map.json").exists()
    assert not corpus_root.joinpath("manifest.json").exists()


def test_migration_force_rollback_restores_previous_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failed forced re-migration restores the previous envelope, map, and
    # manifest byte for byte instead of leaving partial new output behind.
    # Different input rows guarantee the would-be new bytes differ from the
    # previous artifacts, so this distinguishes rollback from a no-op.
    import healthcare_rag.ingestion.migration as migration_module

    paths = _run_migration(tmp_path)
    previous = {key: paths[key].read_bytes() for key in ("output", "map", "manifest")}
    different_rows = [
        {
            "id": 99,
            "text": "Entirely different row text.",
            "contextualized": "Entirely different row text.",
            "page_numbers": [9],
        }
    ]

    def boom(*_args: object, **_kwargs: object) -> None:
        raise CorpusValidationError("injected manifest failure")

    monkeypatch.setattr(migration_module, "write_corpus_manifest", boom)
    with pytest.raises(CorpusValidationError, match="injected"):
        _run_migration(tmp_path, rows=different_rows, force=True)
    for key, expected in previous.items():
        assert paths[key].read_bytes() == expected, key


def test_convert_legacy_rows_returns_records_and_map(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source-pdf-bytes")
    records, entries = convert_legacy_rows(LEGACY_ROWS, source, Product.METFORMIN)
    assert len(records) == 2
    assert len(entries) == 2
    assert records[0].product is Product.METFORMIN
    assert records[0].token_count > 0
    assert len(records[0].content_sha256) == 64


def test_migration_accepts_metadata_headings(tmp_path: Path) -> None:
    rows = [
        {
            "id": 0,
            "text": "Storage information for the synthetic monograph.",
            "contextualized": "Storage information for the synthetic monograph.",
            "page_numbers": [3],
            "metadata": {"headings": ["Storage", "Conditions"]},
        }
    ]
    paths = _run_migration(tmp_path, rows=rows)
    payload = json.loads(paths["output"].read_text())
    assert payload["chunks"][0]["heading_path"] == ["Storage", "Conditions"]


def test_migration_rejects_non_array_input(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    chunks_dir = corpus_root / "chunks"
    sources_dir = corpus_root / "sources"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sources_dir.mkdir(parents=True, exist_ok=True)
    source = sources_dir / "lipitor.pdf"
    source.write_bytes(b"source-pdf-bytes")
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"not": "an array"}))
    with pytest.raises(ValueError, match="JSON array"):
        migrate(
            legacy,
            source,
            chunks_dir / "chunks_lipitor.json",
            Product.LIPITOR,
            map_path=chunks_dir / "migration-map.json",
            manifest_path=corpus_root / "manifest.json",
        )
