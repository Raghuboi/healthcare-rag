"""Packaging-layout contract tests for the mechanical src/ migration (Plan 002)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import healthcare_rag
from healthcare_rag.settings import Settings, _corpus_path, default_eval_dataset
from tests.support.paths import REPO_ROOT


def test_importable_code_lives_under_src() -> None:
    package_path = Path(healthcare_rag.__file__).resolve()
    assert package_path.is_relative_to(REPO_ROOT / "src"), (
        f"package imported from {package_path}, expected under {REPO_ROOT / 'src'}"
    )


def test_no_stale_root_package_dir() -> None:
    assert not (REPO_ROOT / "healthcare_rag").exists(), (
        "stale root package directory must be removed by the src/ migration"
    )


def test_root_import_resolves_through_install_not_root_dir() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import healthcare_rag; print(healthcare_rag.__file__)"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    imported = Path(result.stdout.strip()).resolve()
    assert not imported.is_relative_to(REPO_ROOT / "healthcare_rag"), (
        f"root import resolved to stale root package at {imported}"
    )
    assert imported.is_relative_to(REPO_ROOT / "src"), (
        f"root import resolved outside src/ at {imported}"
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


def test_default_runtime_resources_resolve() -> None:
    settings = Settings(generator="extractive")
    assert settings.data_dir.is_dir()
    assert settings.docs_dir.is_dir()
    assert (settings.data_dir / "chunks_lipitor.json").is_file()
    assert (settings.data_dir / "chunks_metformin.json").is_file()
    assert (settings.docs_dir / "lipitor.pdf").is_file()
    assert (settings.docs_dir / "metformin.pdf").is_file()
    assert default_eval_dataset().is_file()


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
    data_dir = packaged / "corpus" / "data"
    data_dir.mkdir(parents=True)
    monkeypatch.setattr("healthcare_rag.settings.resources.files", lambda _name: packaged)
    assert _corpus_path("data") == data_dir


def test_unknown_corpus_resource_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("healthcare_rag.settings.resources.files", lambda _name: tmp_path)
    with pytest.raises(FileNotFoundError, match="corpus resource"):
        _corpus_path("does-not-exist")
