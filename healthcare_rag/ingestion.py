"""Single owner of the canonical corpus format: manifest models, chunk contracts,
fingerprint/identity helpers, and the `healthcare-rag ingest` command.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal

from pydantic import Field, ValidationError, ValidationInfo, field_validator, model_validator

from healthcare_rag.domain.catalog import Product, entry_for, product_catalog, product_ids
from healthcare_rag.domain.strict import StrictModel

SCHEMA_VERSION: Literal["1"] = "1"

PARSER_VERSION = "docling-2"
CHUNKER_VERSION = "hybrid-1"

DEFAULT_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_TARGET = 512
DEFAULT_CHUNK_OVERLAP = 64

_WIRE_TUPLE_FIELDS = ("heading_path", "page_numbers", "chunks", "entries")

_TOKEN = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Canonical contracts
# ---------------------------------------------------------------------------


class CanonicalModel(StrictModel):
    """Strict canonical contract; only JSON wire parsing normalizes shapes."""

    @field_validator("product", mode="before", check_fields=False)
    @classmethod
    def _parse_wire_product(cls, value: object, info: ValidationInfo) -> object:
        """Convert JSON product strings while keeping Python-mode inputs strict."""
        if isinstance(value, str) and info.mode == "json":
            return Product(value)
        return value

    @field_validator(*_WIRE_TUPLE_FIELDS, mode="before", check_fields=False)
    @classmethod
    def _parse_wire_tuples(cls, value: object, info: ValidationInfo) -> object:
        """Convert JSON arrays to tuples without coercing Python-mode values."""
        if isinstance(value, list) and info.mode == "json":
            return tuple(value)
        return value


class SourceSpan(CanonicalModel):
    """A verified span in the source document, or ``None`` when unavailable."""

    page: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_range(self) -> SourceSpan:
        """Require a non-negative half-open source character range."""
        if self.start > self.end:
            raise ValueError("source span start must not exceed end")
        return self


class ChunkRecord(CanonicalModel):
    """One canonical chunk with stable identity and full provenance."""

    chunk_id: str = Field(min_length=24, max_length=24)
    schema_version: Literal["1"] = SCHEMA_VERSION
    product: Product
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str = Field(min_length=16, max_length=16)
    content_sha256: str = Field(min_length=64, max_length=64)
    parser_fingerprint: str = Field(min_length=1)
    chunker_fingerprint: str = Field(min_length=1)
    embedding_model: str | None = None
    embedding_fingerprint: str | None = None
    source_span: SourceSpan | None = None
    heading_path: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    text: str = Field(min_length=1)
    contextualized: str = Field(min_length=1)
    token_count: int = Field(ge=0)


class IndexFingerprint(CanonicalModel):
    """Configuration fingerprint of the lexical index built from the corpus."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    parser_fingerprint: str
    chunker_fingerprint: str
    embedding_model: str | None = None
    chunk_target: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)
    digest: str = Field(min_length=64, max_length=64)


class CorpusSource(CanonicalModel):
    """The source document a canonical corpus file was extracted from."""

    filename: str
    sha256: str = Field(min_length=64, max_length=64)
    revision: str = Field(min_length=16, max_length=16)


class CanonicalCorpusFile(CanonicalModel):
    """The canonical envelope format for one product's chunk corpus."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    product: Product
    source: CorpusSource
    parser_fingerprint: str
    chunker_fingerprint: str
    index_fingerprint: IndexFingerprint
    chunks: tuple[ChunkRecord, ...]


class ProductManifestEntry(CanonicalModel):
    """Per-product record inside the corpus manifest."""

    file: str
    source_sha256: str = Field(min_length=64, max_length=64)
    source_revision: str = Field(min_length=16, max_length=16)
    chunk_count: int = Field(ge=0)
    parser_fingerprint: str
    chunker_fingerprint: str


class CorpusManifest(CanonicalModel):
    """Validated description of the whole canonical corpus and its index config."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    corpus_fingerprint: str = Field(min_length=64, max_length=64)
    index_fingerprint: IndexFingerprint
    products: dict[str, ProductManifestEntry]

    @model_validator(mode="after")
    def _validate_product_keys(self) -> CorpusManifest:
        """Require manifest keys to agree with the reviewed product catalog."""
        known = set(product_ids())
        unknown = sorted(set(self.products) - known)
        if unknown:
            raise ValueError(f"unknown product keys in manifest: {', '.join(unknown)}")
        return self


# ---------------------------------------------------------------------------
# Stable algorithms: tokenization, hashing, identity, fingerprints
# ---------------------------------------------------------------------------


def tokenize(value: str) -> tuple[str, ...]:
    """Split text into lowercased alphanumeric tokens (lexical tokenizer)."""
    return tuple(_TOKEN.findall(value.casefold()))


def count_tokens(value: str) -> int:
    """Token count of the retrieval text using the shared lexical tokenizer."""
    return len(tokenize(value))


def content_sha256(text: str) -> str:
    """Hash of the canonical authority text as stored (UTF-8 bytes)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_sha256(path: Path) -> str:
    """Hash of the source document bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chunk_id(
    source_hash: str,
    product: Product,
    heading_path: tuple[str, ...],
    text: str,
) -> str:
    """Deterministic evidence id for one chunk."""
    material = "\0".join(
        (
            source_hash,
            PARSER_VERSION,
            CHUNKER_VERSION,
            product.value,
            "/".join(heading_path),
            " ".join(text.split()),
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()[:24]


def make_index_fingerprint(
    *,
    chunk_target: int,
    chunk_overlap: int,
    embedding_model: str | None = None,
) -> IndexFingerprint:
    """Deterministic index configuration fingerprint (lexical index has no embedding)."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "parser_fingerprint": PARSER_VERSION,
        "chunker_fingerprint": CHUNKER_VERSION,
        "embedding_model": embedding_model,
        "chunk_target": chunk_target,
        "chunk_overlap": chunk_overlap,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return IndexFingerprint(
        schema_version=SCHEMA_VERSION,
        parser_fingerprint=PARSER_VERSION,
        chunker_fingerprint=CHUNKER_VERSION,
        embedding_model=embedding_model,
        chunk_target=chunk_target,
        chunk_overlap=chunk_overlap,
        digest=digest,
    )


# ---------------------------------------------------------------------------
# Manifest load/validate/write
# ---------------------------------------------------------------------------


class ManifestError(Exception):
    """A corpus manifest is missing, unreadable, or invalid."""


class CorpusValidationError(ManifestError):
    """Canonical corpus files disagree with the manifest or each other."""


def file_digest(path: Path) -> str:
    """SHA-256 of a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_corpus_fingerprint(file_hashes: Mapping[str, str]) -> str:
    """Stable corpus fingerprint over the canonical file set."""
    material = "\0".join(f"{name}:{digest}" for name, digest in sorted(file_hashes.items()))
    return hashlib.sha256(material.encode()).hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write bytes atomically (temp file + rename), leaving no partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def json_bytes(model: object) -> bytes:
    """Deterministic sorted-key JSON bytes for a pydantic model."""
    from pydantic import BaseModel

    if not isinstance(model, BaseModel):
        raise TypeError("json_bytes requires a pydantic model")
    return (
        json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )


def load_manifest(path: Path) -> CorpusManifest:
    """Load the canonical corpus manifest (or None when absent)."""
    try:
        raw = path.read_text(encoding="utf-8")
        json.loads(raw)
    except OSError as error:
        raise ManifestError(f"corpus manifest is unreadable: {path.name}") from error
    except json.JSONDecodeError as error:
        raise ManifestError(f"corpus manifest is not valid JSON: {path.name}") from error
    try:
        return CorpusManifest.model_validate_json(raw)
    except ValidationError as error:
        raise ManifestError(f"corpus manifest failed schema validation: {path.name}") from error


def validate_corpus(
    manifest: CorpusManifest,
    data_dir: Path,
    docs_dir: Path,
    *,
    expected_index_fingerprint: IndexFingerprint | None = None,
) -> tuple[ChunkRecord, ...]:
    """Validate a corpus directory against the canonical manifest."""
    known = {entry.product_id.value for entry in product_catalog()}
    missing_products = sorted(known - set(manifest.products))
    if missing_products:
        raise CorpusValidationError(
            f"manifest is missing product entries: {', '.join(missing_products)}"
        )
    records: list[ChunkRecord] = []
    seen_ids: set[str] = set()
    chunks_dir = data_dir / "chunks"
    manifest_files = {Path(entry.file).name for entry in manifest.products.values()}
    for extra in sorted(chunks_dir.glob("*.json")):
        if extra.name == "migration-map.json" or extra.name.startswith("migration-map-"):
            continue
        if extra.name not in manifest_files:
            raise CorpusValidationError(f"unexpected canonical corpus file: {extra.name}")
    for product_value in sorted(manifest.products):
        entry = manifest.products[product_value]
        product_records = _validate_canonical_file(
            data_dir / entry.file, entry, Product(product_value), docs_dir, manifest
        )
        for record in product_records:
            if record.chunk_id in seen_ids:
                raise CorpusValidationError("duplicate chunk ids in canonical corpus")
            seen_ids.add(record.chunk_id)
        records.extend(product_records)
    _validate_corpus_fingerprint(manifest, data_dir)
    _validate_index_fingerprint(manifest, expected_index_fingerprint)
    return tuple(records)


def _validate_canonical_file(
    path: Path,
    entry: ProductManifestEntry,
    product: Product,
    docs_dir: Path,
    manifest: CorpusManifest,
) -> tuple[ChunkRecord, ...]:
    """Validate one canonical envelope and return its immutable records."""
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except OSError as error:
        raise CorpusValidationError(f"canonical corpus file is unreadable: {path.name}") from error
    except json.JSONDecodeError as error:
        raise CorpusValidationError(
            f"canonical corpus file is not valid JSON: {path.name}"
        ) from error
    if isinstance(payload, list):
        raise CorpusValidationError(
            f"legacy corpus rows are not accepted in {path.name}; run the migration command"
        )
    try:
        envelope = CanonicalCorpusFile.model_validate_json(raw)
    except ValidationError as error:
        raise CorpusValidationError(
            f"canonical corpus envelope failed validation: {path.name}"
        ) from error
    if envelope.product is not product:
        raise CorpusValidationError("canonical file product does not match manifest")
    if envelope.index_fingerprint != manifest.index_fingerprint:
        raise CorpusValidationError("canonical index fingerprint does not match manifest")
    if envelope.source.sha256 != entry.source_sha256:
        raise CorpusValidationError("canonical source hash does not match manifest")
    if envelope.source.revision != entry.source_revision:
        raise CorpusValidationError("canonical source revision does not match manifest")
    if (
        envelope.parser_fingerprint != entry.parser_fingerprint
        or envelope.chunker_fingerprint != entry.chunker_fingerprint
    ):
        raise CorpusValidationError("canonical fingerprints do not match manifest")
    if len(envelope.chunks) != entry.chunk_count:
        raise CorpusValidationError(f"canonical chunk count mismatch for {path.name}")
    _validate_source_document(docs_dir, envelope)
    for record in envelope.chunks:
        if content_sha256(record.text) != record.content_sha256:
            raise CorpusValidationError("chunk content hash does not match its text")
        if record.token_count != count_tokens(record.contextualized):
            raise CorpusValidationError("chunk token count does not match its retrieval text")
        if record.source_sha256 != entry.source_sha256:
            raise CorpusValidationError("chunk source hash does not match manifest")
        recomputed = make_chunk_id(
            record.source_sha256, record.product, record.heading_path, record.text
        )
        if recomputed != record.chunk_id:
            raise CorpusValidationError("canonical chunk id does not match its content")
    return envelope.chunks


def _validate_source_document(docs_dir: Path, envelope: CanonicalCorpusFile) -> None:
    """Verify the source document exists and matches the envelope hash."""
    pdf_path = docs_dir / envelope.source.filename
    try:
        actual = source_sha256(pdf_path)
    except OSError as error:
        raise CorpusValidationError(
            f"source document is missing: {envelope.source.filename}"
        ) from error
    if actual != envelope.source.sha256:
        raise CorpusValidationError("source document hash does not match manifest")


def _validate_corpus_fingerprint(manifest: CorpusManifest, data_dir: Path) -> None:
    """Recompute the corpus digest from canonical file bytes and compare it."""
    file_hashes = {
        Path(entry.file).name: file_digest(data_dir / entry.file)
        for entry in manifest.products.values()
    }
    expected = compute_corpus_fingerprint(file_hashes)
    if expected != manifest.corpus_fingerprint:
        raise CorpusValidationError("canonical corpus fingerprint does not match manifest")


def _validate_index_fingerprint(
    manifest: CorpusManifest, expected: IndexFingerprint | None = None
) -> None:
    """Validate the accepted index digest or an explicit experiment fingerprint."""
    if expected is not None:
        if manifest.index_fingerprint != expected:
            raise CorpusValidationError("index fingerprint does not match experiment config")
        return
    expected = make_index_fingerprint(
        chunk_target=manifest.index_fingerprint.chunk_target,
        chunk_overlap=manifest.index_fingerprint.chunk_overlap,
        embedding_model=manifest.index_fingerprint.embedding_model,
    )
    if expected != manifest.index_fingerprint:
        raise CorpusValidationError("index fingerprint does not match configuration")


def write_corpus_manifest(
    corpus_root: Path,
    output_path: Path,
    index_fingerprint: IndexFingerprint,
) -> CorpusManifest:
    """Persist the corpus manifest (atomic, UTF-8)."""
    entries: dict[str, ProductManifestEntry] = {}
    file_hashes: dict[str, str] = {}
    chunks_dir = corpus_root / "chunks"
    canonical_paths = sorted(
        chunks_dir / entry.chunk_filename
        for entry in product_catalog()
        if (chunks_dir / entry.chunk_filename).is_file()
    )
    for canonical_path in canonical_paths:
        raw = canonical_path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if isinstance(payload, list):
            # A legacy array in the chunks directory has not been converted
            # yet; it is never included in the manifest and the runtime
            # validator rejects it.
            continue
        envelope = CanonicalCorpusFile.model_validate_json(raw)
        if envelope.index_fingerprint != index_fingerprint:
            raise CorpusValidationError(
                "canonical file index fingerprint disagrees with migration configuration"
            )
        product = envelope.product.value
        entries[product] = ProductManifestEntry(
            file=f"chunks/{canonical_path.name}",
            source_sha256=envelope.source.sha256,
            source_revision=envelope.source.revision,
            chunk_count=len(envelope.chunks),
            parser_fingerprint=envelope.parser_fingerprint,
            chunker_fingerprint=envelope.chunker_fingerprint,
        )
        file_hashes[canonical_path.name] = file_digest(canonical_path)
    if not entries:
        raise CorpusValidationError("no canonical corpus files found to manifest")
    manifest = CorpusManifest(
        schema_version=SCHEMA_VERSION,
        corpus_fingerprint=compute_corpus_fingerprint(file_hashes),
        index_fingerprint=index_fingerprint,
        products=entries,
    )
    atomic_write_bytes(output_path, json_bytes(manifest))
    return manifest


# ---------------------------------------------------------------------------
# Ingest command (pinned Docling pipeline)
# ---------------------------------------------------------------------------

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
    """Convert one file to text via Docling (deterministic, strict)."""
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
    """Extract canonical chunks from one converted document."""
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


__all__ = [
    "CHUNKER_VERSION",
    "PARSER_VERSION",
    "SCHEMA_VERSION",
    "CanonicalCorpusFile",
    "CanonicalModel",
    "ChunkRecord",
    "CorpusManifest",
    "CorpusSource",
    "CorpusValidationError",
    "IndexFingerprint",
    "IngestionError",
    "ManifestError",
    "ProductManifestEntry",
    "SourceSpan",
    "atomic_write_bytes",
    "build_parser",
    "compute_corpus_fingerprint",
    "content_sha256",
    "count_tokens",
    "default_output",
    "file_digest",
    "json_bytes",
    "load_manifest",
    "main",
    "make_chunk_id",
    "make_index_fingerprint",
    "review_checklist",
    "source_sha256",
    "tokenize",
    "validate_corpus",
    "write_corpus_manifest",
]
