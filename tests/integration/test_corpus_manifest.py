"""Manifest load/validate tests: uniqueness, fingerprint and source consistency. Each test function
covers one validation family and keeps every per-check assertion, so the loader contract is
exercised end to end with a compact collected count.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.ingestion import (
    CorpusValidationError,
    _validate_index_fingerprint,
    compute_corpus_fingerprint,
    file_digest,
    load_manifest,
    make_index_fingerprint,
    validate_corpus,
    write_corpus_manifest,
)
from tests.fixtures import build_synthetic_corpus


def _corpus(tmp_path: Path):
    return build_synthetic_corpus(tmp_path)


def _fresh_corpus(tmp_path: Path, name: str):
    """A fresh synthetic corpus in a unique subdirectory (scenario isolation)."""
    return build_synthetic_corpus(tmp_path / name)


def test_index_fingerprint_rejections_and_manifest_write_contract(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("lipitor.json")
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

    paths = _fresh_corpus(tmp_path, "test_corpus_fingerprint_tamper")
    canonical = paths.chunks_dir.joinpath("lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    with pytest.raises(CorpusValidationError, match="fingerprint"):
        validate_corpus(load_manifest(paths.manifest_path), paths.data_dir, paths.docs_dir)

    # Write contract: noncanonical legacy rows and migration-map leftovers fail
    # clearly; config disagreement and empty data fail.
    paths = _fresh_corpus(tmp_path, "test_write_manifest_contract-legacy")
    paths.chunks_dir.joinpath("lipitor.json").write_text(
        json.dumps([{"id": 0, "text": "legacy row"}])
    )
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="legacy array rows"):
        write_corpus_manifest(
            paths.data_dir, tmp_path / "manifest-new.json", manifest.index_fingerprint
        )
    with pytest.raises(CorpusValidationError, match="legacy array rows"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    paths = _fresh_corpus(tmp_path, "test_write_manifest_contract-migration-map")
    paths.chunks_dir.joinpath("migration-map.json").write_text("{}", encoding="utf-8")
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="unexpected canonical corpus file"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    paths = _fresh_corpus(tmp_path, "test_write_manifest_contract-config")
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="disagrees with the index configuration"):
        write_corpus_manifest(paths.data_dir, tmp_path / "manifest-new.json", different)
    empty = tmp_path / "empty-data"
    empty.mkdir()
    with pytest.raises(CorpusValidationError, match="no canonical corpus files"):
        write_corpus_manifest(
            empty,
            tmp_path / "manifest-new.json",
            make_index_fingerprint(chunk_target=512, chunk_overlap=64),
        )
