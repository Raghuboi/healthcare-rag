"""Optional official-monograph ingestion command (pinned Docling pipeline).

``healthcare-rag-ingest-monograph`` parses an official monograph PDF with the
same pinned Docling configuration that produced the canonical corpus
(docling-slim 2.121, docling-ibm-models, opencv-python-headless, scipy;
chunk target 512, overlap 64, tokenizer
``sentence-transformers/all-MiniLM-L6-v2``, ``merge_peers``,
``repeat_table_header``, OCR disabled, table structure enabled) and writes
the legacy chunk-row JSON array that ``healthcare-rag-migrate-chunks``
consumes as its input (id/text/contextualized/metadata.headings/
page_numbers).

The Docling stack lives in the optional ``ingestion-docling`` dependency
group and is imported lazily at command time (via importlib inside
:func:`_docling`), so the default install never imports it. Model weights
download into the Hugging Face cache on first run; set ``HF_HUB_OFFLINE=1``
once the cache is warm.

The command is deliberately bounded: it never writes into the canonical
corpus tree. It writes only the legacy rows file and prints the exact
migration command to run next, plus a human review checklist.

Note on ``--chunk-overlap``: the legacy pipeline recorded overlap 64 in the
migration index fingerprint, but the pinned docling 2.121 hybrid chunker has
no overlap parameter (it manages chunk boundaries by ``max_tokens`` only).
The flag is kept for fingerprint parity with
``healthcare-rag-migrate-chunks --chunk-overlap``; it does not alter 2.121
chunk boundaries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from healthcare_rag.domain.product_catalog import entry_for
from healthcare_rag.domain.products import Product

DEFAULT_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_TARGET = 512
DEFAULT_CHUNK_OVERLAP = 64
DEFAULT_OUTPUT_DIR = Path("artifacts/ingestion")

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


def default_output(product: Product) -> Path:
    """The default legacy-rows output path for one product."""
    return DEFAULT_OUTPUT_DIR / f"legacy_rows_{product.value}.json"


def build_parser() -> argparse.ArgumentParser:
    """Build the ingest-monograph argument parser."""
    parser = argparse.ArgumentParser(
        prog="healthcare-rag-ingest-monograph",
        description=(
            "Parse an official monograph PDF with the pinned Docling pipeline "
            "and write the legacy chunk-row JSON that "
            "healthcare-rag-migrate-chunks consumes."
        ),
    )
    parser.add_argument("pdf", type=Path, help="official monograph PDF path")
    parser.add_argument(
        "--product",
        type=Product,
        required=True,
        help="catalog product id (e.g. lipitor, metformin, luxturna)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("legacy rows output path (default: artifacts/ingestion/legacy_rows_<product>.json)"),
    )
    parser.add_argument("--chunk-target", type=int, default=DEFAULT_CHUNK_TARGET)
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=(
            "legacy overlap parameter kept for migration-fingerprint parity; "
            "docling 2.121 chunkers have no overlap knob"
        ),
    )
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    return parser


def next_command(output: Path, pdf: Path, product: Product) -> str:
    """The exact migration command to run after the human review gate."""
    return (
        f"healthcare-rag-migrate-chunks {output} {pdf} "
        f"corpus/chunks/chunks_{product.value}.json --product {product.value} "
        f"--manifest-output corpus/manifest.json --force"
    )


def review_checklist() -> tuple[str, ...]:
    """The review checklist printed after a successful extraction."""
    return _REVIEW_CHECKLIST


def _docling() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType, ModuleType]:
    """Import the pinned Docling modules lazily via importlib.

    The Docling stack is optional and must never load with the default
    install. importlib.import_module (not an import statement) keeps the
    provider-sdk-confinement import contract intact: with
    ``include_external_packages`` enabled, the linter's static analysis
    catches even function-level imports of external packages, and this
    mirrors the index CLI's lazy gateway (``_default_gateway_factory``).
    """
    try:
        import importlib

        chunking = importlib.import_module("docling.chunking")
        base_models = importlib.import_module("docling.datamodel.base_models")
        pipeline_options = importlib.import_module("docling.datamodel.pipeline_options")
        converter = importlib.import_module("docling.document_converter")
        tokenizer = importlib.import_module("docling_core.transforms.chunker.tokenizer.huggingface")
    except ImportError as error:
        raise IngestionError(
            "docling is not installed; install the ingestion-docling group with "
            "`uv sync --locked --group ingestion-docling`"
        ) from error
    return chunking, base_models, pipeline_options, converter, tokenizer


def _extract_rows(
    pdf_path: Path,
    *,
    chunk_target: int,
    tokenizer: str,
) -> list[dict[str, object]]:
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
    rows: list[dict[str, object]] = []
    for index, chunk in enumerate(chunker.chunk(result.document), start=1):
        headings = [str(heading) for heading in chunk.meta.headings or ()]
        pages: list[int] = []
        for doc_item in chunk.meta.doc_items:
            for prov in doc_item.prov:
                pages.append(int(prov.page_no))
        rows.append(
            {
                "id": index,
                "text": chunk.text,
                "contextualized": chunker.contextualize(chunk),
                "metadata": {"headings": headings},
                "page_numbers": sorted(set(pages)),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest command; typed failures exit nonzero without a traceback."""
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output if args.output is not None else default_output(args.product)
    if not args.pdf.is_file():
        print(f"error: monograph PDF not found: {args.pdf}", file=sys.stderr)
        return 1
    try:
        # Catalog membership: the enum and the catalog are validated together
        # at import, so this is a defensive re-check of the operator contract.
        entry_for(args.product)
    except KeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    try:
        rows = _extract_rows(args.pdf, chunk_target=args.chunk_target, tokenizer=args.tokenizer)
    except IngestionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not rows:
        print(
            f"error: no text chunks extracted from {args.pdf}; the PDF may be "
            "scanned and OCR is disabled",
            file=sys.stderr,
        )
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} legacy rows to {output}")
    print(f"next: {next_command(output, args.pdf, args.product)}")
    print("review checklist (before migrating):")
    for item in review_checklist():
        print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
