"""Risk-owned root test module: ingestion. The ingest command tests pin the exact file-based output
contract: a tiny real PDF produces valid canonical chunks, re-runs are byte-deterministic, existing
output is refused without ``--force``, invalid product/source/output fails cleanly, and the written
output is accepted by the index command's corpus loader. The Docling stack is an optional dependency
group (``ingest``) that the default environment never installs, so the extraction cases
skip without it while the pure-CLI cases run everywhere. The TEI embedder wire contract (empty-body
health, unset endpoint) is owned by the root retrieval/runtime tests.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from healthcare_rag.domain.catalog import Product
from healthcare_rag.ingestion import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    CanonicalCorpusFile,
    load_manifest,
    main,
    make_chunk_id,
    source_sha256,
)
from healthcare_rag.retrieval.indexing import load_corpus
from tests.fixtures import REPO_ROOT, build_synthetic_corpus

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"
TINY_MONOGRAPH = FIXTURE_DIR / "tiny-monograph.pdf"


def _argv(data_root: Path, product: str = "lipitor", *, force: bool = False) -> list[str]:
    args = ["--product", product, "--source", str(TINY_MONOGRAPH)]
    args += ["--output", str(data_root / "chunks" / f"{product}.json")]
    return [*args, "--force"] if force else args


def _run(product: str, source: Path, output: Path, *, force: bool = False) -> int:
    argv = ["--product", product, "--source", str(source), "--output", str(output)]
    return main([*argv, "--force"]) if force else main(argv)


def test_ingest_tiny_pdf_produces_valid_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data_root = tmp_path / "data"
    source_hash = source_sha256(TINY_MONOGRAPH)
    assert main(_argv(data_root)) == 0
    envelope_path = data_root / "chunks" / "lipitor.json"
    manifest_path = data_root / "manifest.json"
    assert envelope_path.is_file() and manifest_path.is_file()
    envelope = CanonicalCorpusFile.model_validate_json(envelope_path.read_text(encoding="utf-8"))
    assert len(envelope.chunks) >= 1
    assert envelope.source.filename == "lipitor.pdf"
    assert (envelope.source.sha256, envelope.source.revision) == (source_hash, source_hash[:16])
    for record in envelope.chunks:
        assert record.product is Product.LIPITOR and record.source_sha256 == source_hash
        assert record.source_revision == source_hash[:16]
        assert record.chunk_id == make_chunk_id(
            source_hash, record.product, record.heading_path, record.text
        )
    manifest = load_manifest(manifest_path)
    entry = manifest.products["lipitor"]
    assert (entry.chunk_count, entry.source_sha256, entry.source_revision) == (
        len(envelope.chunks),
        source_hash,
        source_hash[:16],
    )
    assert (entry.parser_fingerprint, entry.chunker_fingerprint) == (
        PARSER_VERSION,
        CHUNKER_VERSION,
    )
    captured = capsys.readouterr()
    assert all(word in captured.out for word in ("wrote", "healthcare-rag index"))
    assert "does not match the reviewed catalog source" in captured.err


def test_ingest_rerun_is_byte_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    chunks_path = tmp_path / "data" / "chunks" / "lipitor.json"
    manifest_path = tmp_path / "data" / "manifest.json"
    assert main(_argv(tmp_path / "data")) == 0
    envelope, manifest = chunks_path.read_bytes(), manifest_path.read_bytes()
    assert main(_argv(tmp_path / "data", force=True)) == 0
    assert chunks_path.read_bytes() == envelope and manifest_path.read_bytes() == manifest


def test_ingest_refuses_existing_output_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    envelope = tmp_path / "data" / "chunks" / "lipitor.json"
    envelope.parent.mkdir(parents=True)
    envelope.write_text("{}", encoding="utf-8")
    assert main(_argv(tmp_path / "data")) == 1
    captured = capsys.readouterr()
    assert "--force" in captured.err
    assert envelope.read_text(encoding="utf-8") == "{}"
    assert not (tmp_path / "data" / "manifest.json").exists()


def test_ingest_invalid_product_or_source_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        _run("not-a-product", TINY_MONOGRAPH, tmp_path / "data" / "chunks" / "x.json")
    assert error.value.code == 2
    absent = tmp_path / "absent.pdf"
    chunks = tmp_path / "data" / "chunks"
    for source, output, marker in (
        (absent, chunks / "lipitor.json", "absent.pdf"),
        (TINY_MONOGRAPH, chunks / "wrong.json", "catalog chunk file"),
        (TINY_MONOGRAPH, tmp_path / "data" / "other" / "lipitor.json", "chunks/"),
    ):
        assert _run("lipitor", source, output) == 1
        assert marker in capsys.readouterr().err


def test_ingest_missing_docling_is_clear(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The default environment (no Docling) fails with a clear install hint, never a traceback."""
    if importlib.util.find_spec("docling") is not None:
        pytest.skip("docling is installed; the happy-path test covers the command")
    assert main(_argv(tmp_path / "out")) == 1
    captured = capsys.readouterr()
    assert "install the ingest group" in captured.err
    assert "uv sync --locked --group ingest" in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "out").exists()


def test_ingest_output_is_accepted_by_index_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    paths = build_synthetic_corpus(tmp_path)
    paths.docs_dir.joinpath("lipitor.pdf").write_bytes(TINY_MONOGRAPH.read_bytes())
    source, output = paths.docs_dir / "lipitor.pdf", paths.chunks_dir / "lipitor.json"
    assert _run("lipitor", source, output, force=True) == 0
    manifest, records = load_corpus(paths.data_dir, paths.docs_dir)
    envelope = CanonicalCorpusFile.model_validate_json(output.read_text(encoding="utf-8"))
    assert manifest.products["lipitor"].chunk_count == len(envelope.chunks)
    assert len(records) == sum(entry.chunk_count for entry in manifest.products.values())
    assert {record.product for record in records} == set(Product)


def test_chunk_id_changes_with_content_and_compacts_whitespace() -> None:
    base = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information.")
    changed = make_chunk_id("a" * 64, Product.LIPITOR, (), "Storage information changed.")
    compact = make_chunk_id("b" * 64, Product.LIPITOR, (), "Store at room temperature.")
    spaced = make_chunk_id("b" * 64, Product.LIPITOR, (), "Store  at   room temperature.")

    assert base != changed
    assert compact == spaced
