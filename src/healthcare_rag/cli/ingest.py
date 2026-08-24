"""Optional official-monograph ingestion command (pinned Docling pipeline).

``healthcare-rag ingest --product <id> --source <pdf> --output <dir>`` parses
an official monograph PDF with the same pinned Docling configuration that
produced the canonical corpus (docling-slim 2.121, chunk target 512, overlap
64, tokenizer ``sentence-transformers/all-MiniLM-L6-v2``, ``merge_peers``,
``repeat_table_header``, OCR disabled, table structure enabled) and writes the
canonical ``CanonicalCorpusFile`` envelope (schema version 1) plus a
regenerated corpus manifest into the output root.

The Docling stack lives in the optional ``ingestion-docling`` dependency group
and is imported lazily (importlib) at command time, so the default install
never imports it and a plain ``uv sync`` never installs it. Model weights
download into the Hugging Face cache on first run; set ``HF_HUB_OFFLINE=1``
once the cache is warm.

The command is deliberately bounded: it never touches Weaviate, never writes
into the tracked corpus tree, refuses to overwrite an existing envelope
without ``--force``, and verifies the written output root (envelope
round-trip, chunk-id / content-hash / token-count recomputation, manifest
entry and corpus-fingerprint agreement) before printing the human review
checklist. Determinism is pinned-version/platform: byte parity with the
shipped corpus is verified by the eval fingerprint gate, never assumed.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from healthcare_rag.domain.product_catalog import entry_for
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    content_sha256,
    count_tokens,
    make_chunk_id,
    make_index_fingerprint,
    source_sha256,
)
from healthcare_rag.ingestion.manifest import (
    ManifestError,
    atomic_write_bytes,
    compute_corpus_fingerprint,
    file_digest,
    json_bytes,
    load_manifest,
    write_corpus_manifest,
)
from healthcare_rag.ingestion.models import (
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusSource,
)

DEFAULT_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_TARGET = 512
DEFAULT_CHUNK_OVERLAP = 64
DEFAULT_OUTPUT_ROOT = Path("artifacts/ingestion")

_REVIEW_CHECKLIST = (
    "headings: heading_path reflects the monograph section tree "
    "(DOSAGE AND ADMINISTRATION, WARNINGS AND PRECAUTIONS, ...)",
    "page_numbers: page references match the PDF pagination",
    "tables: table chunks repeat the table header (repeat_table_header)",
    "dose and contraindication content present and uncorrupted",
    "chunk boundaries: no truncated sentences at the 512-token target",
    "OCR note: do_ocr=false, so a scanned PDF yields no text and must be "
    "replaced with a text-layer source",
)


class IngestionError(Exception):
    """Typed operator error; the message is safe to print at the process boundary."""


class _VerificationError(Exception):
    """The written output failed one of the post-write verification checks."""


def default_output(product: Product) -> Path:
    """The default output corpus root for one product."""
    return DEFAULT_OUTPUT_ROOT / product.value


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingest`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="healthcare-rag ingest",
        description=(
            "Parse an official monograph PDF with the pinned Docling pipeline "
            "and write a canonical CanonicalCorpusFile envelope plus a "
            "regenerated corpus manifest into the output root."
        ),
    )
    parser.add_argument(
        "--product",
        type=Product,
        required=True,
        help="catalog product id (e.g. lipitor, metformin, luxturna)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="official monograph PDF path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "output corpus root (default: artifacts/ingestion/<product>); "
            "chunks/, monographs/, and manifest.json are written there"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing output envelope",
    )
    parser.add_argument("--chunk-target", type=int, default=DEFAULT_CHUNK_TARGET)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    return parser


def review_checklist() -> tuple[str, ...]:
    """The review checklist printed after a successful extraction."""
    return _REVIEW_CHECKLIST


def _docling() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType, ModuleType]:
    """Import the pinned Docling modules lazily via importlib.

    The Docling stack is optional and must never load with the default
    install. ``importlib.import_module`` (not an import statement) keeps the
    provider-SDK confinement import contract intact: with
    ``include_external_packages`` enabled, the linter's static analysis
    catches even function-level imports of external packages.
    """
    try:
        chunking = importlib.import_module("docling.chunking")
        base_models = importlib.import_module("docling.datamodel.base_models")
        pipeline_options = importlib.import_module("docling.datamodel.pipeline_options")
        converter_mod = importlib.import_module("docling.document_converter")
        tokenizer_mod = importlib.import_module(
            "docling_core.transforms.chunker.tokenizer.huggingface"
        )
    except ImportError as error:
        raise IngestionError(
            "docling is not installed; install the ingestion-docling group with "
            "`uv sync --locked --group ingestion-docling`"
        ) from error
    return chunking, base_models, pipeline_options, converter_mod, tokenizer_mod


@dataclass(frozen=True)
class _ParsedChunk:
    """One Docling chunk normalized to the canonical record inputs."""

    text: str
    contextualized: str
    heading_path: tuple[str, ...]
    page_numbers: tuple[int, ...]


def _extract_chunks(
    pdf_path: Path,
    *,
    chunk_target: int,
    tokenizer: str,
) -> tuple[_ParsedChunk, ...]:
    """Parse and chunk one PDF with the pinned Docling 2.121 pipeline."""
    chunking, base_models, pipeline_options_mod, converter_mod, tokenizer_mod = _docling()

    pipeline_options = pipeline_options_mod.PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.mode = pipeline_options_mod.TableFormerMode.ACCURATE
    pipeline_options.table_structure_options.do_cell_matching = True
    converter = converter_mod.DocumentConverter(
        allowed_formats=[base_models.InputFormat.PDF],
        format_options={
            base_models.InputFormat.PDF: converter_mod.PdfFormatOption(
                pipeline_options=pipeline_options
            )
        },
    )
    chunker = chunking.HybridChunker(
        tokenizer=tokenizer_mod.HuggingFaceTokenizer.from_pretrained(
            model_name=tokenizer, max_tokens=chunk_target
        ),
        merge_peers=True,
        repeat_table_header=True,
    )
    result = converter.convert(pdf_path)
    parsed: list[_ParsedChunk] = []
    for chunk in chunker.chunk(result.document):
        headings = tuple(str(heading) for heading in chunk.meta.headings or ())
        pages: set[int] = set()
        for doc_item in chunk.meta.doc_items or ():
            for prov in doc_item.prov:
                pages.add(int(prov.page_no))
        parsed.append(
            _ParsedChunk(
                text=chunk.text,
                contextualized=chunker.contextualize(chunk),
                heading_path=headings,
                page_numbers=tuple(sorted(pages)),
            )
        )
    return tuple(parsed)


def _verify_output(
    output_root: Path,
    envelope_path: Path,
    expected: CanonicalCorpusFile,
) -> None:
    """Verify the written corpus root after the writes have landed."""
    manifest = load_manifest(output_root / "manifest.json")
    entry = manifest.products.get(expected.product.value)
    if entry is None:
        raise _VerificationError("regenerated manifest is missing the product entry")
    if (
        entry.chunk_count != len(expected.chunks)
        or entry.source_sha256 != expected.source.sha256
        or entry.source_revision != expected.source.revision
        or entry.parser_fingerprint != expected.parser_fingerprint
        or entry.chunker_fingerprint != expected.chunker_fingerprint
    ):
        raise _VerificationError("regenerated manifest entry disagrees with the envelope")
    written = CanonicalCorpusFile.model_validate_json(envelope_path.read_text(encoding="utf-8"))
    if written != expected:
        raise _VerificationError("written envelope does not round-trip")
    for record in written.chunks:
        recomputed = make_chunk_id(
            record.source_sha256, record.product, record.heading_path, record.text
        )
        if recomputed != record.chunk_id:
            raise _VerificationError("chunk id does not recompute from its content")
        if content_sha256(record.text) != record.content_sha256:
            raise _VerificationError("chunk content hash does not recompute from its text")
        if count_tokens(record.contextualized) != record.token_count:
            raise _VerificationError("chunk token count does not recompute from its text")
    file_hashes = {
        Path(entry.file).name: file_digest(output_root / entry.file)
        for entry in manifest.products.values()
    }
    if compute_corpus_fingerprint(file_hashes) != manifest.corpus_fingerprint:
        raise _VerificationError("corpus fingerprint does not recompute from written files")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest command; typed failures exit nonzero without a traceback."""
    args = build_parser().parse_args(argv)
    product = args.product
    source = args.source
    try:
        catalog = entry_for(product)
    except KeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not source.is_file():
        print(f"error: monograph PDF not found: {source}", file=sys.stderr)
        return 1
    if args.chunk_target < 1 or args.chunk_overlap < 0:
        print(
            "error: --chunk-target must be >= 1 and --chunk-overlap must be >= 0",
            file=sys.stderr,
        )
        return 1
    source_hash = source_sha256(source)
    if source_hash != catalog.source_sha256:
        print(
            "warning: source PDF does not match the reviewed catalog source "
            f"for {product.value} (catalog revision {catalog.source_revision}); "
            "the output will fail runtime corpus validation until the catalog "
            "source identity is updated",
            file=sys.stderr,
        )
    output_root = args.output if args.output is not None else default_output(product)
    envelope_path = output_root / "chunks" / catalog.chunk_filename
    if envelope_path.exists() and not args.force:
        print(
            f"error: output envelope already exists: {envelope_path}; pass --force to overwrite",
            file=sys.stderr,
        )
        return 1
    try:
        parsed = _extract_chunks(source, chunk_target=args.chunk_target, tokenizer=args.tokenizer)
    except IngestionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not parsed:
        print(
            f"error: no text chunks extracted from {source}; the PDF may be "
            "scanned and OCR is disabled",
            file=sys.stderr,
        )
        return 1
    records = tuple(
        ChunkRecord(
            chunk_id=make_chunk_id(source_hash, product, chunk.heading_path, chunk.text),
            product=product,
            source_sha256=source_hash,
            source_revision=source_hash[:16],
            content_sha256=content_sha256(chunk.text),
            parser_fingerprint=PARSER_VERSION,
            chunker_fingerprint=CHUNKER_VERSION,
            heading_path=chunk.heading_path,
            page_numbers=chunk.page_numbers,
            text=chunk.text,
            contextualized=chunk.contextualized,
            token_count=count_tokens(chunk.contextualized),
        )
        for chunk in parsed
    )
    envelope = CanonicalCorpusFile(
        product=product,
        source=CorpusSource(
            filename=catalog.source_filename,
            sha256=source_hash,
            revision=source_hash[:16],
        ),
        parser_fingerprint=PARSER_VERSION,
        chunker_fingerprint=CHUNKER_VERSION,
        index_fingerprint=make_index_fingerprint(
            chunk_target=args.chunk_target, chunk_overlap=args.chunk_overlap
        ),
        chunks=records,
    )
    docs_dir = output_root / "monographs"
    chunks_dir = output_root / "chunks"
    docs_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(docs_dir / catalog.source_filename, source.read_bytes())
    atomic_write_bytes(envelope_path, json_bytes(envelope))
    try:
        write_corpus_manifest(
            output_root, output_root / "manifest.json", envelope.index_fingerprint
        )
        _verify_output(output_root, envelope_path, envelope)
    except (ManifestError, _VerificationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {len(records)} canonical chunks to {envelope_path}")
    print(f"wrote corpus manifest to {output_root / 'manifest.json'}")
    print("review checklist:")
    for item in review_checklist():
        print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
