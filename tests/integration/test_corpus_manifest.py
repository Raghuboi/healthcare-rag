"""Manifest load/validate tests: uniqueness, fingerprint and source consistency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.ingestion.manifest import (
    CorpusValidationError,
    ManifestError,
    compute_corpus_fingerprint,
    file_digest,
    load_manifest,
    validate_corpus,
)
from tests.support.corpus import build_synthetic_corpus


def _corpus(tmp_path: Path):
    return build_synthetic_corpus(tmp_path)


def test_load_manifest_parses_written_manifest(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    assert manifest.products["lipitor"].chunk_count == 2
    assert manifest.products["metformin"].chunk_count == 2
    assert len(manifest.corpus_fingerprint) == 64
    assert len(manifest.index_fingerprint.digest) == 64


def test_validate_corpus_accepts_pristine_corpus(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    assert len(records) == 4
    assert {record.product.value for record in records} == {"lipitor", "metformin"}


def test_duplicate_chunk_ids_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.data_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"].append(payload["chunks"][0])
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest_payload = json.loads(paths.manifest_path.read_text())
    manifest_payload["products"]["lipitor"]["chunk_count"] = 3
    paths.manifest_path.write_text(json.dumps(manifest_payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="duplicate"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_tampered_chunk_content_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.data_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["text"] = payload["chunks"][0]["text"] + " tampered"
    payload["chunks"][0]["content_sha256"] = "0" * 64
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="content hash"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_chunk_id_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.data_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["chunk_id"] = "f" * 24
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="chunk id"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_tampered_corpus_file_changes_fingerprint(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    canonical = paths.data_dir.joinpath("chunks_lipitor.json")
    canonical.write_text(canonical.read_text() + " ")
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="fingerprint"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_manifest_source_hash_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.manifest_path.read_text())
    payload["products"]["lipitor"]["source_sha256"] = "0" * 64
    paths.manifest_path.write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="source"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_stale_source_pdf_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.docs_dir.joinpath("lipitor.pdf").write_bytes(b"different source pdf bytes")
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="source"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_legacy_rows_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.data_dir.joinpath("chunks_lipitor.json").write_text(
        json.dumps([{"id": 0, "text": "legacy row", "contextualized": "legacy row"}])
    )
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="legacy"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_missing_product_file_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.data_dir.joinpath("chunks_lipitor.json").unlink()
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_manifest_missing_supported_product_rejected(tmp_path: Path) -> None:
    # A manifest that covers only one supported product must fail runtime
    # validation: missing products are rejected, not merely unknown keys.
    paths = _corpus(tmp_path)
    payload = json.loads(paths.manifest_path.read_text())
    del payload["products"]["metformin"]
    paths.manifest_path.write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="missing product"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_envelope_index_fingerprint_mismatch_rejected(tmp_path: Path) -> None:
    # Reviewer reproduction: tampering the envelope's index fingerprint AND
    # refreshing the corpus fingerprint used to pass validation because no
    # check compared each canonical file's index fingerprint to the manifest's.
    paths = _corpus(tmp_path)
    canonical = paths.data_dir.joinpath("chunks_lipitor.json")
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


def test_missing_manifest_raises_typed_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "missing-manifest.json")


def test_invalid_manifest_json_raises_typed_error(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{not json")
    with pytest.raises(ManifestError):
        load_manifest(manifest_path)


def test_manifest_error_messages_never_contain_corpus_content(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    secret = "SECRET_CORPUS_PAYLOAD_MARKER"
    manifest_path.write_text(f'{{"{secret}": "broken')
    with pytest.raises(ManifestError) as info:
        load_manifest(manifest_path)
    assert secret not in str(info.value)
