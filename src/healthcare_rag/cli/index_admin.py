"""Explicit local retrieval-index administration commands."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from healthcare_rag.adapters.retrieval.local_bm25 import load_local_corpus
from healthcare_rag.adapters.retrieval.local_dense import build_dense_index
from healthcare_rag.retrieval.dense import DenseIndexMetadata, load_retrieval_config
from healthcare_rag.settings import Settings

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OUTPUT = _REPO_ROOT / "artifacts" / "experiments" / "retrieval" / "index"


def default_retrieval_config() -> Path:
    """Resolve the reviewed dense/RRF config from a wheel or source checkout."""
    packaged = resources.files("healthcare_rag").joinpath(
        "corpus", "configs", "retrieval", "minilm-l6-v2-rrf.yaml"
    )
    if packaged.is_file():
        return Path(str(packaged))
    checkout = _REPO_ROOT / "configs" / "retrieval" / "minilm-l6-v2-rrf.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed retrieval config not found")


def doctor_payload(config_path: Path, index_dir: Path) -> dict[str, object]:
    """Inspect local state only; never import models or access the network."""
    dependency_available = importlib.util.find_spec("sentence_transformers") is not None
    config = load_retrieval_config(config_path)
    files = {
        "metadata": (index_dir / "metadata.json").is_file(),
        "evidence_ids": (index_dir / "evidence-ids.json").is_file(),
        "embeddings": (index_dir / "embeddings.npy").is_file(),
    }
    metadata_valid = False
    corpus_matches = False
    config_matches = False
    if files["metadata"]:
        try:
            payload = json.loads((index_dir / "metadata.json").read_text())
            metadata = DenseIndexMetadata.model_validate(payload)
            settings = Settings()
            corpus = load_local_corpus(settings.data_dir, settings.docs_dir)
            metadata_valid = True
            corpus_matches = metadata.corpus_fingerprint == corpus.corpus_fingerprint
            config_matches = metadata.config_fingerprint == config.fingerprint
        except (OSError, ValueError, json.JSONDecodeError):
            metadata_valid = False
    prepared = (
        dependency_available
        and all(files.values())
        and metadata_valid
        and corpus_matches
        and config_matches
    )
    return {
        "schema_version": 1,
        "profile": "retrieval-dense",
        "prepared": prepared,
        "dependency_available": dependency_available,
        "files": files,
        "metadata_valid": metadata_valid,
        "corpus_matches": corpus_matches,
        "config_matches": config_matches,
        "config_fingerprint": config.fingerprint,
    }


def _build(config_path: Path, output: Path) -> int:
    """Build one explicit local dense index and print content-free metadata."""
    config = load_retrieval_config(config_path)
    settings = Settings()
    corpus = load_local_corpus(settings.data_dir, settings.docs_dir)
    metadata = build_dense_index(corpus, config, output)
    print(
        json.dumps(
            {
                "status": "built",
                "output": str(output),
                "document_count": metadata.document_count,
                "dimension": metadata.dimension,
                "index_fingerprint": metadata.index_fingerprint,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the read-only doctor and explicit index-build command parser."""
    parser = argparse.ArgumentParser(prog="healthcare-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="inspect optional local index status")
    doctor.add_argument("--format", choices=("json", "text"), default="text")
    doctor.add_argument("--config", type=Path, default=default_retrieval_config())
    doctor.add_argument("--index-dir", type=Path, default=_DEFAULT_OUTPUT)
    build = subparsers.add_parser(
        "build-index",
        help="explicitly download the pinned model and build a local dense index",
    )
    build.add_argument("--config", type=Path, default=default_retrieval_config())
    build.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch local index administration without implicit model preparation."""
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        payload = doctor_payload(args.config, args.index_dir)
        if args.format == "json":
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"dense retrieval prepared: {payload['prepared']}")
        return 0
    if args.command == "build-index":
        return _build(args.config, args.output)
    return 2
