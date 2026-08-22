"""Optional Docling PDF ingestion adapter for isolated chunking experiments.

Docling and Transformers are imported only inside :func:`build_docling_runtime`.
Importing the default application never imports or initializes parser models.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.chunking import ChunkingConfig, contextualize_with_overlap
from healthcare_rag.ingestion.identity import (
    content_sha256,
    count_tokens,
    make_chunk_id,
    source_sha256,
)
from healthcare_rag.ingestion.models import ChunkRecord, SourceSpan


class DoclingUnavailable(RuntimeError):
    """The optional ingestion-docling group is not installed or usable."""


class TokenizerLike(Protocol):
    """Minimal tokenizer contract used by overlap accounting."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


class ChunkerLike(Protocol):
    """Provider-neutral document chunking and contextualization contract."""

    def chunk(self, dl_doc: object, **kwargs: object) -> Iterable[object]: ...

    def contextualize(self, chunk: object) -> str: ...


class ConverterLike(Protocol):
    """Provider-neutral PDF conversion contract."""

    def convert(self, source: Path) -> object: ...


class HFTokenizerLike(Protocol):
    """Subset of a Hugging Face tokenizer required by the adapter."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str | list[str]: ...


class HFTokenizerAdapter:
    """Narrow tokenizer interface used by overlap and experiment accounting."""

    def __init__(self, tokenizer: HFTokenizerLike) -> None:
        self._tokenizer = tokenizer

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Normalize provider token IDs to a concrete integer list."""
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        """Decode one token sequence and reject provider batch-shaped output."""
        result = self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
        if not isinstance(result, str):
            raise TypeError("tokenizer decode returned multiple sequences")
        return result


@dataclass(frozen=True)
class DoclingRuntime:
    """Explicitly constructed converter/chunker/tokenizer ownership bundle."""

    converter: ConverterLike
    chunker: ChunkerLike
    tokenizer: TokenizerLike


@dataclass(frozen=True)
class ParsedDocument:
    """Adapter-owned opaque document; provider types never leave this module."""

    document: object


@dataclass(frozen=True)
class ConvertedCorpus:
    """Canonical candidate records plus content-safe experiment diagnostics."""

    records: tuple[ChunkRecord, ...]
    model_token_counts: tuple[int, ...]
    table_chunks: int
    table_chunks_missing_header: int


def build_docling_runtime(config: ChunkingConfig) -> DoclingRuntime:
    """Build the optional parser/chunker runtime with OCR explicitly disabled."""
    try:
        base_models = import_module("docling.datamodel.base_models")
        pipeline_options = import_module("docling.datamodel.pipeline_options")
        converter_module = import_module("docling.document_converter")
        hybrid_module = import_module("docling_core.transforms.chunker.hybrid_chunker")
        tokenizer_module = import_module("docling_core.transforms.chunker.tokenizer.huggingface")
        transformers = import_module("transformers")
    except ImportError as error:
        raise DoclingUnavailable(
            "Docling ingestion is optional; run `uv sync --group ingestion-docling`"
        ) from error

    options = pipeline_options.PdfPipelineOptions()
    options.do_ocr = config.do_ocr
    options.do_table_structure = config.do_table_structure
    converter = converter_module.DocumentConverter(
        format_options={
            base_models.InputFormat.PDF: converter_module.PdfFormatOption(pipeline_options=options)
        }
    )
    hf_tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.tokenizer_model,
        revision=config.tokenizer_revision,
    )
    # Reserve the configured overlap budget so the final retrieval text,
    # including prior-tail context, still fits the reviewed target.
    tokenizer = tokenizer_module.HuggingFaceTokenizer(
        tokenizer=hf_tokenizer,
        max_tokens=config.chunk_target - config.chunk_overlap,
    )
    chunker = hybrid_module.HybridChunker(
        tokenizer=tokenizer,
        merge_peers=config.merge_peers,
        repeat_table_header=config.repeat_table_header,
    )
    return DoclingRuntime(
        converter=converter,
        chunker=chunker,
        tokenizer=HFTokenizerAdapter(hf_tokenizer),
    )


def convert_pdf(
    pdf_path: Path,
    product: Product,
    config: ChunkingConfig,
    *,
    runtime: DoclingRuntime | None = None,
) -> ConvertedCorpus:
    """Convert one PDF into canonical records without touching accepted data."""
    active = runtime or build_docling_runtime(config)
    parsed = parse_pdf(active, pdf_path)
    return convert_document(
        parsed,
        pdf_path,
        product,
        config,
        runtime=active,
    )


def parse_pdf(runtime: DoclingRuntime, pdf_path: Path) -> ParsedDocument:
    """Parse once for reuse across several reviewed chunker configs."""
    result = runtime.converter.convert(source=pdf_path)
    document = getattr(result, "document", None)
    if document is None:
        raise ValueError("Docling conversion produced no document")
    return ParsedDocument(document=document)


def convert_document(
    parsed: ParsedDocument,
    pdf_path: Path,
    product: Product,
    config: ChunkingConfig,
    *,
    runtime: DoclingRuntime,
) -> ConvertedCorpus:
    """Chunk an already-converted document so candidate configs share parsing."""
    chunks = tuple(runtime.chunker.chunk(parsed.document))
    if not chunks:
        raise ValueError("Docling conversion produced no chunks")
    return records_from_chunks(
        chunks,
        chunker=runtime.chunker,
        tokenizer=runtime.tokenizer,
        pdf_path=pdf_path,
        product=product,
        config=config,
    )


def records_from_chunks(
    chunks: tuple[object, ...],
    *,
    chunker: ChunkerLike,
    tokenizer: TokenizerLike,
    pdf_path: Path,
    product: Product,
    config: ChunkingConfig,
) -> ConvertedCorpus:
    """Pure conversion seam used by contract tests and the real adapter."""
    source_hash = source_sha256(pdf_path)
    revision = source_hash[:16]
    records: list[ChunkRecord] = []
    model_counts: list[int] = []
    previous_text: str | None = None
    table_chunks = 0
    missing_headers = 0

    for chunk in chunks:
        text = str(getattr(chunk, "text", "")).strip()
        if not text:
            continue
        meta = getattr(chunk, "meta", None)
        headings = tuple(str(value) for value in (getattr(meta, "headings", None) or ()))
        doc_items = tuple(getattr(meta, "doc_items", ()) or ())
        pages = _page_numbers(doc_items)
        source_span = _source_span(doc_items)
        base_context = str(active_context(chunker, chunk)).strip()
        contextualized = contextualize_with_overlap(
            previous_text,
            base_context or text,
            tokenizer=tokenizer,
            overlap_tokens=config.chunk_overlap,
            max_tokens=config.chunk_target,
        )
        token_ids = tokenizer.encode(contextualized, add_special_tokens=False)
        if len(token_ids) > config.chunk_target:
            raise ValueError(
                f"Docling chunk exceeds tokenizer target: {len(token_ids)} > {config.chunk_target}"
            )
        is_table = _is_table_chunk(doc_items, text)
        if is_table:
            table_chunks += 1
            if config.repeat_table_header and not _has_markdown_header(text):
                missing_headers += 1
        record = ChunkRecord(
            chunk_id=make_chunk_id(source_hash, product, headings, text),
            product=product,
            source_sha256=source_hash,
            source_revision=revision,
            content_sha256=content_sha256(text),
            parser_fingerprint=config.parser_fingerprint,
            chunker_fingerprint=config.chunker_fingerprint,
            embedding_model=None,
            embedding_fingerprint=None,
            source_span=source_span,
            heading_path=headings,
            page_numbers=pages,
            text=text,
            contextualized=contextualized,
            token_count=count_tokens(contextualized),
        )
        records.append(record)
        model_counts.append(len(token_ids))
        previous_text = text

    if not records:
        raise ValueError("all Docling chunks were empty")
    if len({record.chunk_id for record in records}) != len(records):
        raise ValueError("Docling candidate produced duplicate chunk ids")
    return ConvertedCorpus(
        records=tuple(records),
        model_token_counts=tuple(model_counts),
        table_chunks=table_chunks,
        table_chunks_missing_header=missing_headers,
    )


def active_context(chunker: ChunkerLike, chunk: object) -> str:
    """Render the provider's metadata-enriched retrieval text."""
    return chunker.contextualize(chunk)


def _page_numbers(doc_items: tuple[object, ...]) -> tuple[int, ...]:
    """Collect stable one-indexed pages from Docling item provenance."""
    pages: set[int] = set()
    for item in doc_items:
        for prov in tuple(getattr(item, "prov", ()) or ()):
            page = getattr(prov, "page_no", None)
            if isinstance(page, int) and page >= 1:
                pages.add(page)
    return tuple(sorted(pages))


def _source_span(doc_items: tuple[object, ...]) -> SourceSpan | None:
    """Return the first valid source character span, when available."""
    for item in doc_items:
        for prov in tuple(getattr(item, "prov", ()) or ()):
            page = getattr(prov, "page_no", None)
            span = getattr(prov, "charspan", None)
            start = getattr(span, "start", None)
            end = getattr(span, "end", None)
            if (
                isinstance(page, int)
                and page >= 1
                and isinstance(start, int)
                and isinstance(end, int)
                and 0 <= start <= end
            ):
                return SourceSpan(page=page, start=start, end=end)
    return None


def _is_table_chunk(doc_items: tuple[object, ...], text: str) -> bool:
    """Identify a table from serialized text or provider item labels."""
    if text.lstrip().startswith("|"):
        return True
    return any("table" in str(getattr(item, "label", "")).casefold() for item in doc_items)


def _has_markdown_header(text: str) -> bool:
    """Detect a repeatable Markdown table header in serialized chunk text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and "---" in lines[1]
