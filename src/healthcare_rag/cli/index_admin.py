"""Explicit local retrieval-index administration commands."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from healthcare_rag.adapters.retrieval.local_bm25 import load_local_corpus
from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.settings import Settings

_CORPUS_FILES = ("manifest.json", "chunks_lipitor.json", "chunks_metformin.json")


def doctor_payload() -> dict[str, object]:
    """Inspect the accepted local BM25 corpus/index state; never touches the network.

    Reports presence, chunk counts per product, and the corpus fingerprint.
    Missing, stale, or malformed local state fails closed with ``prepared``
    false; the payload never carries raw corpus content.
    """
    settings = Settings()
    corpus_present = all((settings.data_dir / name).is_file() for name in _CORPUS_FILES)
    try:
        corpus = load_local_corpus(settings.data_dir, settings.docs_dir)
    except (CorpusUnavailable, OSError, ValueError):
        return {
            "schema_version": 1,
            "profile": "local-bm25",
            "prepared": False,
            "corpus_present": corpus_present,
            "corpus_fingerprint": None,
            "evidence_count": 0,
            "product_chunk_counts": {},
        }
    return {
        "schema_version": 1,
        "profile": "local-bm25",
        "prepared": True,
        "corpus_present": True,
        "corpus_fingerprint": corpus.corpus_fingerprint,
        "evidence_count": len(corpus.evidence_by_id),
        "product_chunk_counts": {
            product.value: stats.total_documents
            for product, stats in sorted(corpus.product_stats.items())
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the read-only local BM25 doctor command parser."""
    parser = argparse.ArgumentParser(prog="healthcare-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser(
        "doctor", help="inspect the accepted local BM25 corpus/index state"
    )
    doctor.add_argument("--format", choices=("json", "text"), default="text")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch local index administration without implicit model preparation."""
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        payload = doctor_payload()
        if args.format == "json":
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"local BM25 corpus prepared: {payload['prepared']}")
        return 0
    return 2
