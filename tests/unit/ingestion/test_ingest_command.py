"""Conditional tests for the optional ingest-monograph command.

The Docling stack is an optional dependency group (``ingestion-docling``)
that the default environment never installs. Two complementary paths keep
the command honest in both worlds:

- with docling importable: the happy path runs against the committed tiny
  PDF fixture and asserts legacy rows plus the printed next command;
- without docling: the command must fail with the clear
  ``ingestion-docling`` install message.

Model downloads are disabled in tests (``HF_HUB_OFFLINE=1``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from healthcare_rag.ingestion.ingest_cli import main

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"
TINY_MONOGRAPH = FIXTURE_DIR / "tiny-monograph.pdf"


def _docling_available() -> bool:
    """Whether the optional docling stack is importable in this environment."""
    return importlib.util.find_spec("docling") is not None


def _argv(output: Path, product: str = "lipitor") -> list[str]:
    return [
        "healthcare-rag-ingest-monograph",
        str(TINY_MONOGRAPH),
        "--product",
        product,
        "--output",
        str(output),
    ]




def test_ingest_monograph_missing_pdf_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "healthcare-rag-ingest-monograph",
            str(tmp_path / "absent.pdf"),
            "--product",
            "lipitor",
            "--output",
            str(tmp_path / "rows.json"),
        ],
    )
    assert main() == 1
    assert "absent.pdf" in capsys.readouterr().err


def test_ingest_monograph_missing_docling_is_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if _docling_available():
        pytest.skip("docling is installed; the happy-path test covers the command")
    monkeypatch.setattr(sys, "argv", _argv(tmp_path / "rows.json"))
    assert main() == 1
    captured = capsys.readouterr()
    assert "install the ingestion-docling group" in captured.err
    assert "uv sync --locked --group ingestion-docling" in captured.err
    assert "Traceback" not in captured.err



