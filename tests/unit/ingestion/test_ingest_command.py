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
import json
import sys
from pathlib import Path

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.ingest_cli import main, next_command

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


def test_ingest_monograph_tiny_fixture_is_committed() -> None:
    assert TINY_MONOGRAPH.is_file()
    assert TINY_MONOGRAPH.stat().st_size > 100


def test_ingest_monograph_rejects_unknown_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", _argv(tmp_path / "rows.json", product="not-a-product"))
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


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


def test_ingest_monograph_prints_exact_next_command(tmp_path: Path) -> None:
    output = tmp_path / "legacy_rows_lipitor.json"
    assert next_command(output, TINY_MONOGRAPH, Product.LIPITOR) == (
        f"healthcare-rag-migrate-chunks {output} {TINY_MONOGRAPH} "
        "corpus/chunks/chunks_lipitor.json --product lipitor "
        "--manifest-output corpus/manifest.json --force"
    )


def test_ingest_monograph_writes_legacy_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("docling")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    output = tmp_path / "rows.json"
    monkeypatch.setattr(sys, "argv", _argv(output))
    assert main() == 0
    rows = json.loads(output.read_text(encoding="utf-8"))
    assert len(rows) >= 1
    row = rows[0]
    assert row["id"] == 1
    assert "fixture" in row["text"]
    assert isinstance(row["contextualized"], str) and row["contextualized"].strip()
    assert row["metadata"]["headings"] == []
    assert row["page_numbers"] == [1]
    captured = capsys.readouterr()
    assert "healthcare-rag-migrate-chunks" in captured.out
    assert "corpus/chunks/chunks_lipitor.json" in captured.out
