"""Conditional tests for the optional ``healthcare-rag ingest`` command.

Five high-value cases pin the restored source-onboarding contract: a tiny
real PDF produces valid canonical chunks, re-runs are byte-deterministic,
existing output is refused without ``--force``, invalid product/source fails
cleanly, and the written output is accepted by the index command's corpus
loader. The Docling stack is an optional dependency group
(``ingestion-docling``) that the default environment never installs, so the
three cases that need extraction skip without it while the two pure-CLI
cases (overwrite guard, invalid inputs) run everywhere. Model downloads are
disabled in tests (``HF_HUB_OFFLINE=1``); all writes go to per-test tmp
corpus roots, never the tracked ``data/`` tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.cli.ingest import main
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
from healthcare_rag.ingestion.weaviate_index import load_corpus
from tests.support.corpus import build_synthetic_corpus

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"
TINY_MONOGRAPH = FIXTURE_DIR / "tiny-monograph.pdf"


def _argv(data_root: Path, product: str = "lipitor", *, force: bool = False) -> list[str]:
    """The exact command shape: --output is a FILE under <root>/chunks/."""
    argv = [
        "--product",
        product,
        "--source",
        str(TINY_MONOGRAPH),
        "--output",
        str(data_root / "chunks" / f"{product}.json"),
    ]
    if force:
        argv.append("--force")
    return argv


def test_ingest_tiny_pdf_produces_valid_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tiny real PDF produces a valid canonical envelope plus a verified manifest."""
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data_root = tmp_path / "data"
    source_hash = source_sha256(TINY_MONOGRAPH)
    assert main(_argv(data_root)) == 0
    envelope_path = data_root / "chunks" / "lipitor.json"
    manifest_path = data_root / "manifest.json"
    assert envelope_path.is_file()
    assert manifest_path.is_file()
    envelope = CanonicalCorpusFile.model_validate_json(envelope_path.read_text(encoding="utf-8"))
    assert len(envelope.chunks) >= 1
    # source revision and evidence identity come from the canonical schema
    assert envelope.source.filename == "lipitor.pdf"
    assert envelope.source.sha256 == source_hash
    assert envelope.source.revision == source_hash[:16]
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
            Path(item.file).name: file_digest(data_root / item.file)
            for item in manifest.products.values()
        }
    )
    assert recomputed == manifest.corpus_fingerprint
    captured = capsys.readouterr()
    assert "wrote" in captured.out
    assert "review checklist" in captured.out
    assert "healthcare-rag index" in captured.out
    # the tiny fixture is not the reviewed catalog source; the command warns
    assert "does not match the reviewed catalog source" in captured.err


def test_ingest_rerun_is_byte_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-running the command with --force produces byte-identical output."""
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data_root = tmp_path / "data"
    assert main(_argv(data_root)) == 0
    envelope_bytes = (data_root / "chunks" / "lipitor.json").read_bytes()
    manifest_bytes = (data_root / "manifest.json").read_bytes()
    assert main(_argv(data_root, force=True)) == 0
    assert (data_root / "chunks" / "lipitor.json").read_bytes() == envelope_bytes
    assert (data_root / "manifest.json").read_bytes() == manifest_bytes


def test_ingest_refuses_existing_output_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An existing output envelope is refused until --force is passed."""
    data_root = tmp_path / "data"
    envelope = data_root / "chunks" / "lipitor.json"
    envelope.parent.mkdir(parents=True)
    envelope.write_text("{}", encoding="utf-8")
    assert main(_argv(data_root)) == 1
    captured = capsys.readouterr()
    assert "--force" in captured.err
    assert envelope.read_text(encoding="utf-8") == "{}"
    assert not (data_root / "manifest.json").exists()


def test_ingest_invalid_product_or_source_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unknown product, missing source, and non-catalog output all fail cleanly."""
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--product",
                "not-a-product",
                "--source",
                str(TINY_MONOGRAPH),
                "--output",
                str(tmp_path / "data" / "chunks" / "x.json"),
            ]
        )
    assert error.value.code == 2
    absent = tmp_path / "absent.pdf"
    assert (
        main(
            [
                "--product",
                "lipitor",
                "--source",
                str(absent),
                "--output",
                str(tmp_path / "data" / "chunks" / "lipitor.json"),
            ]
        )
        == 1
    )
    assert "absent.pdf" in capsys.readouterr().err
    # catalogue validation: the output must be the catalog chunk file name
    assert (
        main(
            [
                "--product",
                "lipitor",
                "--source",
                str(TINY_MONOGRAPH),
                "--output",
                str(tmp_path / "data" / "chunks" / "wrong.json"),
            ]
        )
        == 1
    )
    assert "catalog chunk file" in capsys.readouterr().err
    # and must live in the chunks/ directory of the corpus root
    assert (
        main(
            [
                "--product",
                "lipitor",
                "--source",
                str(TINY_MONOGRAPH),
                "--output",
                str(tmp_path / "data" / "other" / "lipitor.json"),
            ]
        )
        == 1
    )
    assert "chunks/" in capsys.readouterr().err


def test_ingest_output_is_accepted_by_index_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ingest output lands in a corpus the index command's loader accepts."""
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    paths = build_synthetic_corpus(tmp_path)
    # Replace the synthetic Lipitor source with the tiny fixture, then let the
    # ingest command rewrite Lipitor's envelope and regenerate the manifest.
    paths.docs_dir.joinpath("lipitor.pdf").write_bytes(TINY_MONOGRAPH.read_bytes())
    assert (
        main(
            [
                "--product",
                "lipitor",
                "--source",
                str(paths.docs_dir / "lipitor.pdf"),
                "--output",
                str(paths.chunks_dir / "lipitor.json"),
                "--force",
            ]
        )
        == 0
    )
    manifest, records = load_corpus(paths.data_dir, paths.docs_dir)
    envelope = CanonicalCorpusFile.model_validate_json(
        (paths.chunks_dir / "lipitor.json").read_text(encoding="utf-8")
    )
    assert manifest.products["lipitor"].chunk_count == len(envelope.chunks)
    assert len(records) == sum(entry.chunk_count for entry in manifest.products.values())
    assert {record.product for record in records} == set(Product)
