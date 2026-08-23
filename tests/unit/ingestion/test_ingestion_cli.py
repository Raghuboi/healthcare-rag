"""Ingestion CLI tests: stable envelopes, no-force refusal, explicit operator command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.cli import main, migrate
from healthcare_rag.ingestion.manifest import CorpusValidationError

LEGACY_ROWS = [
    {
        "id": 1,
        "text": "Storage information.",
        "contextualized": "Storage information.",
        "page_numbers": [3],
    }
]


def _migrate_args(tmp_path: Path) -> dict[str, Path]:
    corpus_root = tmp_path / "corpus"
    chunks_dir = corpus_root / "chunks"
    sources_dir = corpus_root / "sources"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sources_dir.mkdir(parents=True, exist_ok=True)
    input_path = tmp_path / "chunks.json"
    source_path = sources_dir / "lipitor.pdf"
    output = chunks_dir / "chunks_lipitor.json"
    map_path = chunks_dir / "migration-map.json"
    manifest_path = corpus_root / "manifest.json"
    input_path.write_text(json.dumps(LEGACY_ROWS))
    source_path.write_bytes(b"source")
    return {
        "input": input_path,
        "source": source_path,
        "output": output,
        "map": map_path,
        "manifest": manifest_path,
    }


def test_migration_requires_force_for_existing_output(tmp_path: Path) -> None:
    paths = _migrate_args(tmp_path)
    migrate(
        paths["input"],
        paths["source"],
        paths["output"],
        Product.LIPITOR,
        map_path=paths["map"],
        manifest_path=paths["manifest"],
    )
    with pytest.raises(FileExistsError, match="force"):
        migrate(
            paths["input"],
            paths["source"],
            paths["output"],
            Product.LIPITOR,
            map_path=paths["map"],
            manifest_path=paths["manifest"],
        )


def test_cli_help_exits_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["healthcare-rag-migrate-chunks", "--help"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 0


def test_cli_full_migration_writes_three_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _migrate_args(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "healthcare-rag-migrate-chunks",
            str(paths["input"]),
            str(paths["source"]),
            str(paths["output"]),
            "--product",
            "lipitor",
            "--map-output",
            str(paths["map"]),
            "--manifest-output",
            str(paths["manifest"]),
        ],
    )
    main()
    assert paths["output"].is_file()
    assert paths["map"].is_file()
    assert paths["manifest"].is_file()


def test_cli_refuses_overwrite_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _migrate_args(tmp_path)
    paths["output"].write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "healthcare-rag-migrate-chunks",
            str(paths["input"]),
            str(paths["source"]),
            str(paths["output"]),
            "--product",
            "lipitor",
            "--map-output",
            str(paths["map"]),
            "--manifest-output",
            str(paths["manifest"]),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1


def test_cli_force_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _migrate_args(tmp_path)
    paths["output"].write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "healthcare-rag-migrate-chunks",
            str(paths["input"]),
            str(paths["source"]),
            str(paths["output"]),
            "--product",
            "lipitor",
            "--map-output",
            str(paths["map"]),
            "--manifest-output",
            str(paths["manifest"]),
            "--force",
        ],
    )
    main()
    envelope = json.loads(paths["output"].read_text())
    assert envelope["chunks"][0]["chunk_id"]


def test_cli_manifest_failure_exits_content_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A CorpusValidationError raised while regenerating the manifest must exit
    # nonzero with a content-free error and no traceback (typed failure at the
    # process boundary, not an uncaught exception).
    paths = _migrate_args(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise CorpusValidationError("injected manifest failure")

    monkeypatch.setattr("healthcare_rag.ingestion.cli.migrate", boom)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "healthcare-rag-migrate-chunks",
            str(paths["input"]),
            str(paths["source"]),
            str(paths["output"]),
            "--product",
            "lipitor",
            "--map-output",
            str(paths["map"]),
            "--manifest-output",
            str(paths["manifest"]),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert "error: injected manifest failure" in captured.err
    assert "Traceback" not in captured.err
