"""Manifest load/validate tests: uniqueness, fingerprint and source consistency.

Each test function covers one validation family and keeps every
per-check assertion, so the loader contract is exercised end to end with a
compact collected count.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.ingestion.identity import make_index_fingerprint
from healthcare_rag.ingestion.manifest import (
    CorpusValidationError,
    _validate_index_fingerprint,
    compute_corpus_fingerprint,
    file_digest,
    load_manifest,
    validate_corpus,
    write_corpus_manifest,
)
from tests.support.corpus import build_synthetic_corpus


def _corpus(tmp_path: Path):
    return build_synthetic_corpus(tmp_path)


def _fresh_corpus(tmp_path: Path, name: str):
    """A fresh synthetic corpus in a unique subdirectory (scenario isolation)."""
    return build_synthetic_corpus(tmp_path / name)


def test_index_fingerprint_rejections(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("chunks_lipitor.json")
    payload = json.loads(canonical.read_text())
    payload["index_fingerprint"]["digest"] = "0" * 64
    canonical.write_text(json.dumps(payload))
    manifest_payload = json.loads(paths.manifest_path.read_text())
    manifest_payload["corpus_fingerprint"] = compute_corpus_fingerprint(
        {
            entry["file"]: file_digest(paths.data_dir / entry["file"])
            for entry in manifest_payload["products"].values()
        }
    )
    paths.manifest_path.write_text(json.dumps(manifest_payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="index fingerprint"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    paths = _fresh_corpus(tmp_path, "test_index_fingerprint_rejections-2")
    manifest = load_manifest(paths.manifest_path)
    tampered = manifest.model_copy(
        update={
            "index_fingerprint": manifest.index_fingerprint.model_copy(update={"digest": "0" * 64})
        }
    )
    with pytest.raises(CorpusValidationError, match="does not match configuration"):
        _validate_index_fingerprint(tampered)
    paths = _fresh_corpus(tmp_path, "test_index_fingerprint_rejections-3")
    manifest = load_manifest(paths.manifest_path)
    different = make_index_fingerprint(chunk_target=511, chunk_overlap=64)
    with pytest.raises(CorpusValidationError, match="experiment config"):
        validate_corpus(
            manifest, paths.data_dir, paths.docs_dir, expected_index_fingerprint=different
        )
    records = validate_corpus(
        manifest,
        paths.data_dir,
        paths.docs_dir,
        expected_index_fingerprint=manifest.index_fingerprint,
    )
    assert len(records) == 6


def test_corpus_fingerprint_tamper_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="fingerprint"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_write_manifest_contract(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.chunks_dir.joinpath("chunks_legacy.json").write_text(
        json.dumps([{"id": 0, "text": "legacy row"}])
    )
    manifest = load_manifest(paths.manifest_path)
    output = tmp_path / "manifest-new.json"
    written = write_corpus_manifest(paths.data_dir, output, manifest.index_fingerprint)
    assert set(written.products) == {"lipitor", "luxturna", "metformin"}
    assert all(entry.file != "chunks_legacy.json" for entry in written.products.values())
    different = make_index_fingerprint(chunk_target=511, chunk_overlap=64)
    with pytest.raises(CorpusValidationError, match="disagrees with migration"):
        write_corpus_manifest(paths.data_dir, tmp_path / "manifest-new.json", different)
    empty = tmp_path / "empty-data"
    empty.mkdir()
    with pytest.raises(CorpusValidationError, match="no canonical corpus files"):
        write_corpus_manifest(
            empty,
            tmp_path / "manifest-new.json",
            make_index_fingerprint(chunk_target=512, chunk_overlap=64),
        )
