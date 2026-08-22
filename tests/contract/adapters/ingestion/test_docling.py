"""Optional Docling adapter contracts and explicit live integration smoke."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from healthcare_rag.adapters.ingestion.docling import (
    ConvertedCorpus,
    DoclingUnavailable,
    convert_pdf,
    records_from_chunks,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.chunking import ChunkingConfig, load_config
from tests.support.paths import REPO_ROOT


class WordTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(f"t{token_id}" for token_id in token_ids)


class FakeChunker:
    def contextualize(self, chunk: object) -> str:
        return f"Heading\n{vars(chunk)['text']}"

    def chunk(self, dl_doc: object):
        del dl_doc
        return ()


@dataclass
class Span:
    start: int
    end: int


@dataclass
class Provenance:
    page_no: int
    charspan: Span


@dataclass
class Item:
    label: str
    prov: tuple[Provenance, ...]


def _config(target: int = 64) -> ChunkingConfig:
    return ChunkingConfig.model_validate(
        {
            "schema_version": 1,
            "id": "fixture",
            "kind": "docling",
            "chunk_target": target,
            "chunk_overlap": 4,
            "parser_fingerprint": "docling-fixture",
            "chunker_fingerprint": "hybrid-fixture",
            "tokenizer_model": "fixture-tokenizer",
        }
    )


def _chunk(text: str, *, table: bool = False) -> object:
    item = Item(
        label="table" if table else "text",
        prov=(Provenance(page_no=3, charspan=Span(start=10, end=20)),),
    )
    return SimpleNamespace(
        text=text,
        meta=SimpleNamespace(headings=["Section"], doc_items=[item]),
    )


def test_fake_chunks_emit_strict_canonical_records(tmp_path: Path) -> None:
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"fixture-pdf")
    converted = records_from_chunks(
        (_chunk("First factual sentence."), _chunk("Second factual sentence.")),
        chunker=FakeChunker(),
        tokenizer=WordTokenizer(),
        pdf_path=pdf,
        product=Product.LIPITOR,
        config=_config(),
    )
    assert isinstance(converted, ConvertedCorpus)
    assert len(converted.records) == 2
    assert converted.records[0].page_numbers == (3,)
    assert converted.records[0].heading_path == ("Section",)
    assert converted.records[0].source_span is not None
    assert converted.records[0].source_span.start == 10
    assert converted.records[0].parser_fingerprint == "docling-fixture"
    assert converted.model_token_counts == tuple(
        len(WordTokenizer().encode(record.contextualized, add_special_tokens=False))
        for record in converted.records
    )


def test_table_header_coherence_is_measured(tmp_path: Path) -> None:
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"fixture-pdf")
    converted = records_from_chunks(
        (_chunk("not a markdown table", table=True),),
        chunker=FakeChunker(),
        tokenizer=WordTokenizer(),
        pdf_path=pdf,
        product=Product.LIPITOR,
        config=_config(),
    )
    assert converted.table_chunks == 1
    assert converted.table_chunks_missing_header == 1


def test_tokenizer_target_is_enforced(tmp_path: Path) -> None:
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"fixture-pdf")
    with pytest.raises(ValueError, match="exceeds tokenizer target"):
        records_from_chunks(
            (_chunk(" ".join(f"word-{index}" for index in range(70))),),
            chunker=FakeChunker(),
            tokenizer=WordTokenizer(),
            pdf_path=pdf,
            product=Product.LIPITOR,
            config=_config(target=64),
        )


def test_missing_optional_group_has_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    original_import = builtins.__import__

    def blocked_import(name: str, *args: object, **kwargs: object):
        if name.startswith("docling"):
            raise ImportError("blocked in test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    from healthcare_rag.adapters.ingestion.docling import build_docling_runtime

    with pytest.raises(DoclingUnavailable, match="ingestion-docling"):
        build_docling_runtime(_config())


@pytest.mark.skipif(
    os.environ.get("RUN_DOCLING_INTEGRATION") != "1",
    reason="explicit opt-in: downloads/loads local Docling models",
)
def test_real_docling_pdf_preserves_pages_headings_and_limits() -> None:
    config = load_config(REPO_ROOT / "configs" / "chunking" / "structured-512.yaml")
    converted = convert_pdf(
        REPO_ROOT / "docs" / "lipitor.pdf",
        Product.LIPITOR,
        config,
    )
    assert converted.records
    assert all(record.page_numbers for record in converted.records)
    assert any(record.heading_path for record in converted.records)
    assert max(converted.model_token_counts) <= config.chunk_target
    assert converted.table_chunks > 0
    assert 0 <= converted.table_chunks_missing_header <= converted.table_chunks
