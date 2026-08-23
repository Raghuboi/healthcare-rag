"""Manifest load/validate tests: uniqueness, fingerprint and source consistency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from healthcare_rag.ingestion.identity import make_index_fingerprint
from healthcare_rag.ingestion.manifest import (
    CorpusValidationError,
    ManifestError,
    _validate_index_fingerprint,
    atomic_write_bytes,
    compute_corpus_fingerprint,
    file_digest,
    json_bytes,
    load_manifest,
    validate_corpus,
    write_corpus_manifest,
)
from tests.support.corpus import build_synthetic_corpus


def _corpus(tmp_path: Path):
    return build_synthetic_corpus(tmp_path)


def test_load_manifest_parses_written_manifest(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    assert manifest.products["lipitor"].chunk_count == 2
    assert manifest.products["metformin"].chunk_count == 2
    assert manifest.products["luxturna"].chunk_count == 2
    assert len(manifest.corpus_fingerprint) == 64
    assert len(manifest.index_fingerprint.digest) == 64


def test_validate_corpus_accepts_pristine_corpus(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    records = validate_corpus(manifest, paths.data_dir, paths.docs_dir)
    assert len(records) == 6
    assert {record.product.value for record in records} == {
        "lipitor",
        "metformin",
        "luxturna",
    }


def test_duplicate_chunk_ids_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"].append(payload["chunks"][0])
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest_payload = json.loads(paths.manifest_path.read_text())
    manifest_payload["products"]["lipitor"]["chunk_count"] = 3
    paths.manifest_path.write_text(json.dumps(manifest_payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="duplicate"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_tampered_chunk_content_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["text"] = payload["chunks"][0]["text"] + " tampered"
    payload["chunks"][0]["content_sha256"] = "0" * 64
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="content hash"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_chunk_id_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["chunk_id"] = "f" * 24
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="chunk id"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_tampered_corpus_file_changes_fingerprint(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    canonical = paths.chunks_dir.joinpath("chunks_lipitor.json")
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
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(
        json.dumps([{"id": 0, "text": "legacy row", "contextualized": "legacy row"}])
    )
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="legacy"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_missing_product_file_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.chunks_dir.joinpath("chunks_lipitor.json").unlink()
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


def test_unexpected_canonical_corpus_file_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.chunks_dir.joinpath("chunks_extra.json").write_text(
        paths.chunks_dir.joinpath("chunks_lipitor.json").read_text()
    )
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="unexpected canonical corpus file"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_invalid_canonical_envelope_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["schema_version"] = "9"
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="failed validation"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_canonical_product_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["product"] = "metformin"
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="product does not match manifest"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_canonical_source_revision_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["source"]["revision"] = "f" * 16
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="source revision does not match"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_canonical_parser_chunker_fingerprint_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["parser_fingerprint"] = "docling-9"
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="fingerprints do not match manifest"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_chunk_count_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.manifest_path.read_text())
    payload["products"]["lipitor"]["chunk_count"] = 3
    paths.manifest_path.write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="chunk count mismatch"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_chunk_token_count_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["token_count"] = 999
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="token count does not match"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_chunk_source_hash_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    payload = json.loads(paths.chunks_dir.joinpath("chunks_lipitor.json").read_text())
    payload["chunks"][0]["source_sha256"] = "0" * 64
    paths.chunks_dir.joinpath("chunks_lipitor.json").write_text(json.dumps(payload))
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="chunk source hash does not match"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_missing_source_document_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.docs_dir.joinpath("lipitor.pdf").unlink()
    manifest = load_manifest(paths.manifest_path)
    with pytest.raises(CorpusValidationError, match="source document is missing"):
        validate_corpus(manifest, paths.data_dir, paths.docs_dir)


def test_expected_experiment_index_fingerprint_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    different = make_index_fingerprint(chunk_target=511, chunk_overlap=64)
    with pytest.raises(CorpusValidationError, match="experiment config"):
        validate_corpus(
            manifest,
            paths.data_dir,
            paths.docs_dir,
            expected_index_fingerprint=different,
        )
    # A matching explicit fingerprint takes the fast path without raising.
    records = validate_corpus(
        manifest,
        paths.data_dir,
        paths.docs_dir,
        expected_index_fingerprint=manifest.index_fingerprint,
    )
    assert len(records) == 6


def test_index_fingerprint_configuration_mismatch_rejected(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    manifest = load_manifest(paths.manifest_path)
    tampered = manifest.model_copy(
        update={
            "index_fingerprint": manifest.index_fingerprint.model_copy(update={"digest": "0" * 64})
        }
    )
    with pytest.raises(CorpusValidationError, match="does not match configuration"):
        _validate_index_fingerprint(tampered)


def test_write_manifest_skips_legacy_arrays(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    paths.chunks_dir.joinpath("chunks_legacy.json").write_text(
        json.dumps([{"id": 0, "text": "legacy row"}])
    )
    manifest = load_manifest(paths.manifest_path)
    output = tmp_path / "manifest-new.json"
    written = write_corpus_manifest(paths.data_dir, output, manifest.index_fingerprint)
    assert set(written.products) == {"lipitor", "luxturna", "metformin"}
    assert all(entry.file != "chunks_legacy.json" for entry in written.products.values())


def test_write_manifest_rejects_disagreeing_fingerprint(tmp_path: Path) -> None:
    paths = _corpus(tmp_path)
    different = make_index_fingerprint(chunk_target=511, chunk_overlap=64)
    with pytest.raises(CorpusValidationError, match="disagrees with migration"):
        write_corpus_manifest(paths.data_dir, tmp_path / "manifest-new.json", different)


def test_write_manifest_requires_canonical_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty-data"
    empty.mkdir()
    with pytest.raises(CorpusValidationError, match="no canonical corpus files"):
        write_corpus_manifest(
            empty,
            tmp_path / "manifest-new.json",
            make_index_fingerprint(chunk_target=512, chunk_overlap=64),
        )


def test_json_bytes_rejects_non_pydantic() -> None:
    with pytest.raises(TypeError, match="pydantic model"):
        json_bytes({"not": "a model"})


def test_atomic_write_cleans_temp_file_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "output.json"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        atomic_write_bytes(target, b"content")
    assert [path.name for path in tmp_path.iterdir()] == ["output.json"]
