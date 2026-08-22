#!/usr/bin/env python3
"""Build and evaluate isolated chunking candidates without mutating accepted data."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import shutil
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from evals.execution import run_suite
from evals.models import load_cases_bytes
from evals.reports import build_report, write_report
from healthcare_rag.adapters.ingestion.docling import (
    DoclingRuntime,
    ParsedDocument,
    build_docling_runtime,
    convert_document,
    parse_pdf,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.chunking import (
    ChunkingConfig,
    candidate_index_fingerprint,
    chunk_statistics,
    load_configs,
)
from healthcare_rag.ingestion.manifest import (
    atomic_write_bytes,
    json_bytes,
    load_manifest,
    validate_corpus,
    write_corpus_manifest,
)
from healthcare_rag.ingestion.models import (
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusSource,
    IndexFingerprint,
)
from healthcare_rag.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "chunking"
ACCEPTED_DATA = REPO_ROOT / "data"
DOCS_DIR = REPO_ROOT / "docs"
DATASET = REPO_ROOT / "evals" / "cases.yaml"
_PRODUCT_FILES = {
    Product.LIPITOR: "lipitor.pdf",
    Product.METFORMIN: "metformin.pdf",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted_hashes() -> dict[str, str]:
    return {
        path.name: _sha256(path) for path in sorted(ACCEPTED_DATA.glob("*.json")) if path.is_file()
    }


def _safe_output(path: Path) -> Path:
    resolved = path.resolve()
    accepted = ACCEPTED_DATA.resolve()
    if resolved == accepted or accepted in resolved.parents:
        raise ValueError("candidate output must not be accepted data or a child of it")
    return resolved


def _prepare_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"candidate output already exists and is non-empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _copy_legacy(output: Path) -> tuple[tuple[ChunkRecord, ...], dict[str, object]]:
    for name in ("chunks_lipitor.json", "chunks_metformin.json", "manifest.json"):
        shutil.copy2(ACCEPTED_DATA / name, output / name)
    manifest = load_manifest(output / "manifest.json")
    records = validate_corpus(manifest, output, DOCS_DIR)
    return records, {"model_token_max": None, "table_chunks": None, "table_header_missing": None}


def _build_structured(
    output: Path,
    config: ChunkingConfig,
    *,
    runtime: DoclingRuntime,
    document_cache: dict[Product, ParsedDocument],
) -> tuple[tuple[ChunkRecord, ...], dict[str, object]]:
    fingerprint = candidate_index_fingerprint(config)
    all_records: list[ChunkRecord] = []
    model_counts: list[int] = []
    table_chunks = 0
    table_missing = 0
    for product, filename in _PRODUCT_FILES.items():
        pdf_path = DOCS_DIR / filename
        if product not in document_cache:
            document_cache[product] = parse_pdf(runtime, pdf_path)
        candidate = convert_document(
            document_cache[product],
            pdf_path,
            product,
            config,
            runtime=runtime,
        )
        source_hash = _sha256(pdf_path)
        envelope = CanonicalCorpusFile(
            product=product,
            source=CorpusSource(filename=filename, sha256=source_hash, revision=source_hash[:16]),
            parser_fingerprint=config.parser_fingerprint,
            chunker_fingerprint=config.chunker_fingerprint,
            index_fingerprint=fingerprint,
            chunks=candidate.records,
        )
        atomic_write_bytes(output / f"chunks_{product.value}.json", json_bytes(envelope))
        all_records.extend(candidate.records)
        model_counts.extend(candidate.model_token_counts)
        table_chunks += candidate.table_chunks
        table_missing += candidate.table_chunks_missing_header
    write_corpus_manifest(output, output / "manifest.json", fingerprint)
    manifest = load_manifest(output / "manifest.json")
    records = validate_corpus(
        manifest,
        output,
        DOCS_DIR,
        expected_index_fingerprint=fingerprint,
    )
    return records, {
        "model_token_max": max(model_counts, default=0),
        "table_chunks": table_chunks,
        "table_header_missing": table_missing,
    }


def _evaluate(
    output: Path, *, expected_index_fingerprint: IndexFingerprint | None
) -> dict[str, object]:
    dataset_bytes = DATASET.read_bytes()
    cases = load_cases_bytes(dataset_bytes)
    settings = Settings(data_dir=output, docs_dir=DOCS_DIR, generator="extractive")
    results, context = asyncio.run(
        run_suite(
            cases,
            settings=settings,
            backend="bm25",
            expected_index_fingerprint=expected_index_fingerprint,
        )
    )
    report = build_report(
        results,
        requested_suite="all",
        dataset_path=DATASET,
        dataset_bytes=dataset_bytes,
        backend="bm25",
        profile="chunking-experiment",
        corpus_fingerprint=context.corpus_fingerprint,
        index_fingerprint=context.index_fingerprint,
        prompt_fingerprint=context.prompt_fingerprint,
        evaluator_fingerprint=context.evaluator_fingerprint,
        source_tree_fingerprint=context.source_tree_fingerprint,
        active_revisions=context.active_revisions,
    )
    report_dir = output / "eval"
    write_report(report, report_dir)
    shutil.copy2(report_dir / "report.json", output / "retrieval-report.json")
    shutil.copy2(report_dir / "report.md", output / "retrieval-report.md")
    return report


def build_candidate(
    config: ChunkingConfig,
    output: Path,
    *,
    document_cache: dict[Product, ParsedDocument],
) -> None:
    output = _safe_output(output)
    _prepare_output(output)
    before = accepted_hashes()
    started = time.monotonic()
    runtime: DoclingRuntime | None = None
    if config.kind == "accepted":
        records, extra = _copy_legacy(output)
    else:
        runtime = build_docling_runtime(config)
        records, extra = _build_structured(
            output,
            config,
            runtime=runtime,
            document_cache=document_cache,
        )
    elapsed = time.monotonic() - started
    stats = chunk_statistics(records)
    stats.update(extra)
    stats.update(
        {
            "schema_version": 1,
            "config_id": config.id,
            "config_fingerprint": config.fingerprint,
            "accepted_corpus_unchanged": accepted_hashes() == before,
        }
    )
    atomic_write_bytes(
        output / "config.json",
        json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True).encode() + b"\n",
    )
    atomic_write_bytes(
        output / "chunk-stats.json",
        json.dumps(stats, indent=2, sort_keys=True).encode() + b"\n",
    )
    report = _evaluate(
        output,
        expected_index_fingerprint=(
            candidate_index_fingerprint(config) if config.kind == "docling" else None
        ),
    )
    hard_gates = report.get("hard_gates")
    if not isinstance(hard_gates, dict):
        raise ValueError("candidate report is missing hard_gates")
    metadata_payload = {
        "schema_version": 1,
        "config_id": config.id,
        "generated_at": datetime.now(UTC).isoformat(),
        "wall_seconds": elapsed,
        "python": platform.python_version(),
        "docling_slim": (metadata.version("docling-slim") if config.kind == "docling" else None),
        "hard_gates_passed": hard_gates.get("passed") is True,
    }
    atomic_write_bytes(
        output / "build-metadata.json",
        json.dumps(metadata_payload, indent=2, sort_keys=True).encode() + b"\n",
    )
    if accepted_hashes() != before:
        raise RuntimeError("accepted corpus changed during candidate build")


def list_configs() -> int:
    rows = load_configs(CONFIG_DIR)
    print(
        json.dumps(
            [
                {
                    "id": config.id,
                    "kind": config.kind,
                    "fingerprint": config.fingerprint,
                    "path": path.relative_to(REPO_ROOT).as_posix(),
                }
                for path, config in rows
            ],
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-configs", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all", action="store_true", help="build every reviewed config")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.list_configs:
        return list_configs()
    cache: dict[Product, ParsedDocument] = {}
    if args.all:
        if args.output is None:
            raise SystemExit("--all requires --output root")
        for _, row_config in load_configs(CONFIG_DIR):
            build_candidate(row_config, args.output / row_config.id, document_cache=cache)
        return 0
    if args.config is None or args.output is None:
        raise SystemExit("provide --config and --output, or --all --output")
    selected = dict(load_configs(args.config.parent)).get(args.config)
    if selected is None:
        from healthcare_rag.ingestion.chunking import load_config

        selected = load_config(args.config)
    build_candidate(selected, args.output, document_cache=cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
