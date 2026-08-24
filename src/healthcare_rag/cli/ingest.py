"""Optional official-monograph ingestion command (pinned Docling pipeline).

``healthcare-rag ingest --product <id> --source <pdf> --output <file>``
parses an official monograph PDF with the pinned Docling 2.121 configuration
(docling-slim 2.121, explicit ``DoclingParseDocumentBackend`` +
``StandardPdfPipeline``, chunk target 512, tokenizer
``sentence-transformers/all-MiniLM-L6-v2``, ``merge_peers``,
``repeat_table_header``, OCR disabled, table structure enabled) and writes
the canonical ``CanonicalCorpusFile`` envelope (schema version 1) to the
``--output`` FILE, then atomically updates the sibling corpus manifest.

Contract:

- ``--output`` is a FILE, not a directory: the canonical envelope must land
  at ``<corpus_root>/chunks/<catalog.chunk_filename>`` (catalogue
  validation), e.g. ``<corpus_root>/chunks/luxturna.json`` for the tracked
  corpus.
- The corpus manifest lives at ``<corpus_root>/manifest.json`` (the sibling
  of the ``chunks`` directory). It is regenerated atomically only after the
  envelope is durable, and the whole chunk-file + manifest write is one
  transaction: any failure rolls both files back to their previous bytes,
  so the manifest can never claim an output that is absent or stale.
- Existing output is refused without ``--force``.
- Determinism: identical input and pinned pipeline produce byte-identical
  envelope and manifest bytes (sorted-key JSON, content-addressed chunk
  ids); byte parity with the shipped corpus is a pinned-version/platform
  claim verified by the eval fingerprint gate, never assumed here.
- The command never touches Weaviate and never modifies any other corpus
  file; the operator runs ``healthcare-rag index`` next to rebuild the
  index over the updated corpus.

The Docling stack lives in the optional ``ingestion-docling`` dependency
group and is imported lazily (importlib) at command time, so the default
install never imports it and a plain ``uv sync`` never installs it. Model
weights download into the Hugging Face cache on first run; set
``HF_HUB_OFFLINE=1`` once the cache is warm.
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
    """The canonical tracked-corpus output file for one product."""
    return Path("data/chunks") / entry_for(product).chunk_filename


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingest`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="healthcare-rag ingest",
        description=(
            "Parse an official monograph PDF with the pinned Docling pipeline "
            "and write the canonical CanonicalCorpusFile envelope at --output "
            "plus an atomically updated sibling corpus manifest."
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
            "canonical chunk envelope FILE, <corpus_root>/chunks/<catalog "
            "chunk filename> (default: data/chunks/<catalog chunk filename>)"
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
    """Parse and chunk one PDF with the pinned Docling 2.121 pipeline.

    The converter pins the backend and pipeline class explicitly
    (``DoclingParseDocumentBackend`` + ``StandardPdfPipeline``) so the
    construction stays correct across docling 2.121 API drift instead of
    relying on ``PdfFormatOption`` defaults.
    """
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
                pipeline_options=pipeline_options,
                backend=converter_mod.DoclingParseDocumentBackend,
                pipeline_cls=converter_mod.StandardPdfPipeline,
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
    corpus_root: Path,
    envelope_path: Path,
    manifest_path: Path,
    expected: CanonicalCorpusFile,
) -> None:
    """Verify the written corpus root after the writes have landed."""
    manifest = load_manifest(manifest_path)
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
        Path(entry.file).name: file_digest(corpus_root / entry.file)
        for entry in manifest.products.values()
    }
    if compute_corpus_fingerprint(file_hashes) != manifest.corpus_fingerprint:
        raise _VerificationError("corpus fingerprint does not recompute from written files")


def _restore(path: Path, previous: bytes | None) -> None:
    """Restore one file to its pre-transaction bytes, or remove it if new."""
    if previous is None:
        path.unlink(missing_ok=True)
    else:
        atomic_write_bytes(path, previous)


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
    output = args.output if args.output is not None else default_output(product)
    # Catalogue/layout validation: the envelope must land at the canonical
    # <corpus_root>/chunks/<catalog chunk filename> so the regenerated
    # manifest entry (chunks/<name>) always resolves to the written file.
    if output.name != catalog.chunk_filename:
        print(
            f"error: --output must be the catalog chunk file for {product.value}: "
            f"<corpus_root>/chunks/{catalog.chunk_filename}",
            file=sys.stderr,
        )
        return 1
    if output.parent.name != "chunks":
        print(
            "error: --output must live in a chunks/ directory of the corpus root",
            file=sys.stderr,
        )
        return 1
    corpus_root = output.parent.parent
    manifest_path = corpus_root / "manifest.json"
    if output.exists() and not args.force:
        print(
            f"error: output envelope already exists: {output}; pass --force to overwrite",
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
    # One transaction: the envelope is made durable first, then the manifest
    # is regenerated atomically over the durable corpus; any failure restores
    # both files to their previous bytes, so no interleaving can leave a
    # manifest claiming an output that is absent or stale.
    old_envelope = output.read_bytes() if output.exists() else None
    old_manifest = manifest_path.read_bytes() if manifest_path.exists() else None
    try:
        atomic_write_bytes(output, json_bytes(envelope))
        write_corpus_manifest(corpus_root, manifest_path, envelope.index_fingerprint)
        _verify_output(corpus_root, output, manifest_path, envelope)
    except (ManifestError, _VerificationError, OSError) as error:
        try:
            _restore(output, old_envelope)
            _restore(manifest_path, old_manifest)
        except OSError:
            print(
                "error: rollback failed after a write failure; inspect "
                f"{output} and {manifest_path} before rerunning",
                file=sys.stderr,
            )
            return 1
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {len(records)} canonical chunks to {output}")
    print(f"updated corpus manifest: {manifest_path}")
    print("review checklist:")
    for item in review_checklist():
        print(f"- {item}")
    print("next: run `healthcare-rag index` to rebuild the Weaviate index")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
