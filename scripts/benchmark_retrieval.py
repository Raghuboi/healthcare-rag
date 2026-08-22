"""Observational retrieval benchmark for the canonical BM25 index (Plan 006).

Records environment, configuration, startup cost (corpus load + index build),
and warm per-query latency samples into a deterministic-config JSON artifact.
This is an observational measurement: no performance claim is made. Privacy
invariant: the artifact never embeds raw monograph content or raw query text —
query strings live only in this executable script, and the artifact records
stable query IDs plus SHA-256 fingerprints of the query text.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.settings import Settings

# Stable query IDs and their fixed synthetic prompts. The prompts are never
# written to the artifact; only the IDs and SHA-256 fingerprints are recorded.
_QUERIES: tuple[tuple[str, str], ...] = (
    ("q1", "How should Lipitor be stored?"),
    ("q2", "What adverse reactions are listed for atorvastatin?"),
    ("q3", "What storage instructions are listed for metformin?"),
    ("q4", "What dosage forms are listed for Glucophage?"),
    ("q5", "What does the metformin monograph say about overdose?"),
    ("q6", "Does the Lipitor monograph discuss warfarin interactions?"),
)
_PRODUCTS: tuple[Product, ...] = (Product.LIPITOR, Product.METFORMIN)
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def measure_startup(data_dir: Path, docs_dir: Path) -> tuple[dict[str, float], LocalCorpusIndex]:
    """Time corpus validation and index construction; return timings and the index."""
    started = time.perf_counter()
    manifest = load_manifest(data_dir / "manifest.json")
    records = validate_corpus(manifest, data_dir, docs_dir)
    loaded = time.perf_counter()
    index = LocalCorpusIndex.from_records(records, manifest)
    built = time.perf_counter()
    return {
        "corpus_load_seconds": loaded - started,
        "index_build_seconds": built - loaded,
        "total_seconds": built - started,
    }, index


async def _measure_warm(
    retriever: LocalBM25Retriever,
    queries: Sequence[tuple[str, str]],
    products: tuple[Product, ...],
    warmup: int,
    runs: int,
) -> dict[str, dict[str, object]]:
    warm: dict[str, dict[str, object]] = {}
    for query_id, query in queries:
        for _ in range(warmup):
            await retriever.retrieve(query, products)
        samples: list[float] = []
        for _ in range(runs):
            started = time.perf_counter()
            await retriever.retrieve(query, products)
            samples.append((time.perf_counter() - started) * 1000.0)
        ordered = sorted(samples)
        warm[query_id] = {
            "samples_ms": samples,
            "min_ms": ordered[0],
            "median_ms": ordered[len(ordered) // 2],
            "max_ms": ordered[-1],
            "mean_ms": sum(samples) / len(samples),
        }
    return warm


def measure_warm(
    retriever: LocalBM25Retriever,
    queries: Sequence[tuple[str, str]],
    products: tuple[Product, ...],
    warmup: int,
    runs: int,
) -> dict[str, dict[str, object]]:
    return asyncio.run(_measure_warm(retriever, queries, products, warmup, runs))


def build_report(
    *,
    backend: str,
    warmup: int,
    runs: int,
    queries: Sequence[tuple[str, str]],
    products: tuple[Product, ...],
    retrieval_limit: int,
    startup: dict[str, float],
    warm: dict[str, dict[str, object]],
) -> dict[str, object]:
    return {
        "config": {
            "backend": backend,
            "warmup": warmup,
            "runs": runs,
            "queries": [
                {
                    "id": query_id,
                    "sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                }
                for query_id, query in queries
            ],
            "products": [product.value for product in products],
            "retrieval_limit": retrieval_limit,
        },
        "environment": {
            "generated_at": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "git_head": _git_head(),
        },
        "startup": startup,
        "warm": warm,
        "summary": {
            "queries": len(queries),
            "warmup_runs": warmup,
            "sampled_runs": runs,
            "note": "observational benchmark; no performance claim is made",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("bm25",), default="bm25")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmarks/bm25-index.json"),
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    settings = Settings()
    data_dir = args.data_dir if args.data_dir is not None else settings.data_dir
    docs_dir = args.docs_dir if args.docs_dir is not None else settings.docs_dir
    startup, index = measure_startup(data_dir, docs_dir)
    retriever = LocalBM25Retriever(index, limit=settings.retrieval_limit)
    warm = measure_warm(retriever, _QUERIES, _PRODUCTS, args.warmup, args.runs)
    report = build_report(
        backend=args.backend,
        warmup=args.warmup,
        runs=args.runs,
        queries=_QUERIES,
        products=_PRODUCTS,
        retrieval_limit=settings.retrieval_limit,
        startup=startup,
        warm=warm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
