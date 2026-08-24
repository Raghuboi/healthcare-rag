"""Conditional tests for the optional ``healthcare-rag ingest`` command.

The Docling stack is an optional dependency group (``ingestion-docling``)
that the default environment never installs. Two complementary paths keep
the command honest in both worlds:

- with docling importable: the happy path runs against the committed tiny
  PDF fixture and asserts the canonical envelope, the regenerated and
  verified manifest, overwrite refusal without ``--force``, and
  byte-identical re-runs (determinism);
- without docling: the command must fail with the clear
  ``ingestion-docling`` install message before any output is written.

Model downloads are disabled in tests (``HF_HUB_OFFLINE=1``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from healthcare_rag.cli.ingest import default_output, main
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    content_sha256,
    count_tokens,
    make_chunk_id,
    source_sha256,
)
from healthcare_rag.ingestion.manifest import (
    compute_corpus_fingerprint,
    file_digest,
    load_manifest,
)
from healthcare_rag.ingestion.models import CanonicalCorpusFile

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"
TINY_MONOGRAPH = FIXTURE_DIR / "tiny-monograph.pdf"


def _docling_available() -> bool:
    """Whether the optional docling stack is importable in this environment."""
    return importlib.util.find_spec("docling") is not None


def _argv(output: Path, product: str = "lipitor", *, force: bool = False) -> list[str]:
    argv = [
        "--product",
        product,
        "--source",
        str(TINY_MONOGRAPH),
        "--output",
        str(output),
    ]
    if force:
        argv.append("--force")
    return argv


def test_ingest_tiny_fixture_is_committed() -> None:
    assert TINY_MONOGRAPH.is_file()
    assert TINY_MONOGRAPH.stat().st_size > 100


def test_ingest_default_output_is_ignored_artifacts_path() -> None:
    assert default_output(Product.LIPITOR) == Path("artifacts/ingestion/lipitor")


def test_ingest_rejects_unknown_product(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--product",
                "not-a-product",
                "--source",
                str(TINY_MONOGRAPH),
                "--output",
                str(tmp_path),
            ]
        )
    assert error.value.code == 2


def test_ingest_missing_source_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    absent = tmp_path / "absent.pdf"
    assert (
        main(["--product", "lipitor", "--source", str(absent), "--output", str(tmp_path / "out")])
        == 1
    )
    assert "absent.pdf" in capsys.readouterr().err


def test_ingest_refuses_overwrite_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out"
    envelope = output / "chunks" / "lipitor.json"
    envelope.parent.mkdir(parents=True)
    envelope.write_text("{}", encoding="utf-8")
    assert main(_argv(output)) == 1
    assert "--force" in capsys.readouterr().err
    assert envelope.read_text(encoding="utf-8") == "{}"


def test_ingest_missing_docling_is_clear(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if _docling_available():
        pytest.skip("docling is installed; the happy-path test covers the command")
    output = tmp_path / "out"
    assert main(_argv(output)) == 1
    captured = capsys.readouterr()
    assert "install the ingestion-docling group" in captured.err
    assert "uv sync --locked --group ingestion-docling" in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


def test_ingest_warns_when_source_is_not_the_reviewed_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if _docling_available():
        pytest.skip("docling is installed; the happy-path test asserts the warning")
    assert main(_argv(tmp_path / "out")) == 1
    captured = capsys.readouterr()
    assert "does not match the reviewed catalog source" in captured.err


def test_ingest_happy_path_writes_canonical_envelope_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    output = tmp_path / "out"
    source_hash = source_sha256(TINY_MONOGRAPH)
    assert main(_argv(output)) == 0
    envelope_path = output / "chunks" / "lipitor.json"
    manifest_path = output / "manifest.json"
    assert envelope_path.is_file()
    assert manifest_path.is_file()
    assert (output / "monographs" / "lipitor.pdf").read_bytes() == TINY_MONOGRAPH.read_bytes()
    envelope = CanonicalCorpusFile.model_validate_json(envelope_path.read_text(encoding="utf-8"))
    assert len(envelope.chunks) >= 1
    for record in envelope.chunks:
        assert record.product == Product.LIPITOR
        assert record.source_sha256 == source_hash
        assert record.source_revision == source_hash[:16]
        assert record.parser_fingerprint == PARSER_VERSION
        assert record.chunker_fingerprint == CHUNKER_VERSION
        assert record.content_sha256 == content_sha256(record.text)
        assert record.token_count == count_tokens(record.contextualized)
        assert record.chunk_id == make_chunk_id(
            source_hash, record.product, record.heading_path, record.text
        )
    manifest = load_manifest(manifest_path)
    entry = manifest.products["lipitor"]
    assert entry.chunk_count == len(envelope.chunks)
    assert entry.source_sha256 == source_hash
    assert entry.source_revision == source_hash[:16]
    assert entry.parser_fingerprint == PARSER_VERSION
    assert entry.chunker_fingerprint == CHUNKER_VERSION
    recomputed = compute_corpus_fingerprint(
        {
            Path(item.file).name: file_digest(output / item.file)
            for item in manifest.products.values()
        }
    )
    assert recomputed == manifest.corpus_fingerprint
    captured = capsys.readouterr()
    assert "wrote" in captured.out
    assert "review checklist" in captured.out
    assert "does not match the reviewed catalog source" in captured.err

    assert main(_argv(output)) == 1  # overwrite refused without --force
    first_envelope = envelope_path.read_bytes()
    first_manifest = manifest_path.read_bytes()
    assert main(_argv(output, force=True)) == 0  # --force re-run
    assert envelope_path.read_bytes() == first_envelope
    assert manifest_path.read_bytes() == first_manifest
