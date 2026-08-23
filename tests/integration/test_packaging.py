"""Packaging-layout contract tests for the mechanical src/ layout migration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import healthcare_rag
from healthcare_rag.domain.product_catalog import product_catalog
from healthcare_rag.ingestion.manifest import load_manifest
from healthcare_rag.settings import _corpus_root, default_eval_dataset
from tests.support.paths import REPO_ROOT


def test_importable_code_lives_under_src() -> None:
    package_path = Path(healthcare_rag.__file__).resolve()
    assert package_path.is_relative_to(REPO_ROOT / "src"), (
        f"package imported from {package_path}, expected under {REPO_ROOT / 'src'}"
    )


def test_root_import_without_installation_fails() -> None:
    # The venv's base interpreter has no project install: isolated mode also
    # drops the repository root from sys.path, so the import can only succeed
    # through a stale root package directory.
    if sys.prefix == sys.base_prefix:
        pytest.skip("not running inside a virtual environment")
    base_python = Path(sys.base_prefix) / "bin" / "python3"
    if not base_python.is_file():
        pytest.skip(f"base interpreter not found at {base_python}")
    result = subprocess.run(
        [str(base_python), "-I", "-c", "import healthcare_rag"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0, "bare import from repository root succeeded without installation"
    assert "ModuleNotFoundError" in result.stderr


def test_packaged_eval_dataset_wins_over_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    packaged = tmp_path / "pkg"
    dataset = packaged / "corpus" / "evals" / "cases.yaml"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("cases: []\n")
    monkeypatch.setattr("healthcare_rag.settings.resources.files", lambda _name: packaged)
    assert default_eval_dataset() == dataset


def test_packaged_corpus_wins_over_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    packaged = tmp_path / "pkg"
    corpus_root = packaged / "corpus"
    corpus_root.mkdir(parents=True)
    monkeypatch.setattr("healthcare_rag.settings.resources.files", lambda _name: packaged)
    assert _corpus_root() == corpus_root


def test_unknown_corpus_resource_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # No packaged corpus and no checkout corpus: resolution fails closed
    # instead of guessing another location.
    monkeypatch.setattr("healthcare_rag.settings.resources.files", lambda _name: tmp_path)
    monkeypatch.setattr(
        "healthcare_rag.settings.__file__", str(tmp_path / "elsewhere" / "settings.py")
    )
    with pytest.raises(FileNotFoundError, match="corpus resource"):
        _corpus_root()


def test_catalog_source_metadata_matches_tracked_manifest() -> None:
    """The reviewed catalog and the tracked corpus manifest must agree.

    Every catalog entry's source identity (filename, SHA-256, revision) and
    chunk file must match the committed manifest, so the catalog can never
    drift from the shipped corpus.
    """
    manifest = load_manifest(REPO_ROOT / "corpus" / "manifest.json")
    for entry in product_catalog():
        manifest_entry = manifest.products[entry.product_id.value]
        assert manifest_entry.source_sha256 == entry.source_sha256
        assert manifest_entry.source_revision == entry.source_revision
        assert Path(manifest_entry.file).name == entry.chunk_filename
        assert (REPO_ROOT / "corpus" / manifest_entry.file).is_file()
        assert (REPO_ROOT / "corpus" / "sources" / entry.source_filename).is_file()
