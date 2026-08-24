"""Packaging-layout contract tests for the mechanical src/ layout migration."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.settings import _corpus_root, default_eval_dataset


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
