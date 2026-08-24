"""Explicit operator commands for the canonical corpus and the Weaviate index.

Two entry points share this module:

- :func:`main` — the legacy chunk-migration command (console script
  ``healthcare-rag-migrate-chunks``), unchanged;
- :func:`index_main` — the Weaviate index operator commands, dispatched as
  ``python -m healthcare_rag.ingestion.cli index <command>``:

  - ``manifest`` — deterministic pre-build view (schema hash, corpus and
    index fingerprints, ordered evidence IDs, embedding identity);
  - ``build`` — embed the canonical chunks through the pinned TEI endpoint
    and write the full index manifest (with the vector checksum) atomically;
  - ``reconcile`` — idempotent create/upsert/prune/verify against the live
    Weaviate; exits nonzero on any mismatch (stale schema, wrong dimension,
    checksum drift, count/parity violations);
  - ``health`` — fail-closed readiness snapshot of Weaviate, the collection,
    the manifest agreement, and the embedding service.

Endpoint defaults are the host-loopback dev ports of the compose stack
(``WEAVIATE_HTTP_URL`` / ``WEAVIATE_GRPC_URL`` / ``EMBEDDING_BASE_URL``,
documented in the operations guide); the app container overrides them with
the compose service DNS names via the same variables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import ManifestError
from healthcare_rag.ingestion.migration import migrate
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    EMBEDDING_INSTRUCTION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    EMBEDDING_POOLING,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    build_manifest,
    canonical_record_order,
    embed_corpus,
    load_corpus,
    load_index_manifest,
    write_index_manifest,
)

DEFAULT_MANIFEST_OUTPUT = Path("artifacts/weaviate-index/manifest.json")


def _default_manifest_path(output: Path) -> Path:
    """Default manifest output beside the corpus root containing ``output``.

    Canonical envelopes live in the corpus ``chunks`` directory, so the
    manifest defaults to the corpus root (one level above); any other output
    location keeps the old beside-the-output default.
    """
    if output.parent.name == "chunks":
        return output.parent.parent / "manifest.json"
    return output.parent / "manifest.json"


def main() -> None:
    """Parse migration arguments and execute one atomic canonical conversion."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a legacy chunk JSON array into the canonical envelope, an "
            "old-to-new evidence ID map, and a regenerated corpus manifest."
        )
    )
    parser.add_argument("input", type=Path, help="legacy chunk JSON array")
    parser.add_argument("source", type=Path, help="source monograph PDF")
    parser.add_argument("output", type=Path, help="canonical chunk envelope output")
    parser.add_argument("--product", type=Product, required=True, help="product value")
    parser.add_argument(
        "--map-output",
        type=Path,
        help="migration map output (default: output parent/migration-map.json)",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="corpus manifest output (default: output parent/manifest.json)",
    )
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    parser.add_argument("--chunk-target", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    map_path = (
        args.map_output
        if args.map_output is not None
        else args.output.parent / "migration-map.json"
    )
    manifest_path = (
        args.manifest_output
        if args.manifest_output is not None
        else _default_manifest_path(args.output)
    )
    try:
        result = migrate(
            args.input,
            args.source,
            args.output,
            args.product,
            map_path=map_path,
            manifest_path=manifest_path,
            force=args.force,
            chunk_target=args.chunk_target,
            chunk_overlap=args.chunk_overlap,
        )
    except (FileExistsError, OSError, ValueError, ManifestError) as error:
        # Typed corpus/manifest failures exit nonzero with a content-free
        # message and no traceback or raw payload at the process boundary.
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"wrote {result.chunk_count} canonical chunks and {result.map_count} "
        f"migration entries to {result.output_path}"
    )


# ---------------------------------------------------------------------------
# Weaviate index operator commands
# ---------------------------------------------------------------------------


def _default_corpus_root() -> Path:
    """Resolve the runtime corpus root without importing settings.

    Mirrors ``settings._corpus_root`` (which ingestion may not import): the
    packaged corpus inside the wheel when present, otherwise the checkout
    ``corpus`` directory.
    """
    packaged = resources.files("healthcare_rag").joinpath("corpus")
    if packaged.is_dir():
        return Path(str(packaged))
    # cli.py lives at src/healthcare_rag/ingestion/, so the checkout corpus
    # root is three parents up from this file's package directory.
    return Path(__file__).resolve().parents[3] / "corpus"


def _env_index_config(batch_size: int | None) -> WeaviateIndexConfig:
    """Build the index config from the documented environment variables."""
    return WeaviateIndexConfig(
        weaviate_http_url=os.environ.get("WEAVIATE_HTTP_URL", "http://127.0.0.1:8080"),
        weaviate_grpc_url=os.environ.get("WEAVIATE_GRPC_URL", "127.0.0.1:50051"),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", "http://127.0.0.1:8001"),
        batch_size=batch_size if batch_size is not None else 8,
    )


def _env_corpus_paths() -> tuple[Path, Path]:
    """Resolve DATA_DIR/DOCS_DIR (app env names) with checkout defaults."""
    root = _default_corpus_root()
    data_dir = Path(os.environ.get("DATA_DIR", str(root)))
    docs_dir = Path(os.environ.get("DOCS_DIR", str(data_dir / "sources")))
    return data_dir, docs_dir


def _default_gateway_factory(config: WeaviateIndexConfig) -> WeaviateGateway:
    """Build the SDK-backed gateway for the index commands.

    Composition bridge: the Weaviate SDK is confined to
    ``adapters/retrieval/weaviate.py`` (provider-sdk-confinement), and
    ``ingestion`` may not import adapters statically (core-lower-bounds), so
    the operator CLI resolves the gateway lazily at command time. The SDK
    itself is still imported only by the named adapter module.
    """
    import importlib
    from typing import cast

    adapter = importlib.import_module("healthcare_rag.adapters.retrieval.weaviate")
    return cast(WeaviateGateway, adapter.build_gateway(config))


def _manager(
    config: WeaviateIndexConfig,
    gateway_factory: Callable[[WeaviateIndexConfig], WeaviateGateway] | None,
) -> WeaviateIndexManager:
    """One manager instance wired to the gateway and the TEI embedder."""
    factory = gateway_factory if gateway_factory is not None else _default_gateway_factory
    gateway = factory(config)
    embedder = TEIEmbedder(
        config.embedding_base_url,
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    return WeaviateIndexManager(config, gateway, embedder)


def _print_json(payload: object) -> None:
    """Deterministic sorted-key JSON to stdout."""
    print(json.dumps(payload, indent=2, sort_keys=True))


def _manifest_view() -> dict[str, object]:
    """The deterministic pre-build manifest view (vector checksum omitted)."""
    corpus_manifest, records = load_corpus(*_env_corpus_paths())
    ordered = canonical_record_order(records)
    counts: dict[str, int] = {}
    for record in ordered:
        counts[record.product.value] = counts.get(record.product.value, 0) + 1
    return {
        "schema_version": "1",
        "kind": "weaviate-index-view",
        "collection": "MonographEvidence",
        "vector_name": "monograph",
        "corpus_fingerprint": corpus_manifest.corpus_fingerprint,
        "index_fingerprint": corpus_manifest.index_fingerprint.digest,
        "schema_hash": MonographEvidenceSchema().hash,
        "evidence_ids": [record.chunk_id for record in ordered],
        "object_count": len(ordered),
        "products": counts,
        "embedding": {
            "model_id": EMBEDDING_MODEL_ID,
            "model_revision": EMBEDDING_MODEL_REVISION,
            "dimension": EMBEDDING_DIMENSION,
            "pooling": EMBEDDING_POOLING,
            "instruction": EMBEDDING_INSTRUCTION,
            "normalize_embeddings": True,
            "embedded_field": "contextualized",
        },
        "note": "vector_checksum is computed by 'index build'",
    }


def _command_manifest(args: argparse.Namespace) -> int:
    """Print the deterministic pre-build manifest view."""
    _print_json(_manifest_view())
    return 0


def _command_build(args: argparse.Namespace) -> int:
    """Embed the canonical corpus and write the full index manifest."""
    config = _env_index_config(args.batch_size)
    corpus_manifest, records = load_corpus(*_env_corpus_paths())
    embedder = TEIEmbedder(
        config.embedding_base_url,
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    vectors = embed_corpus(
        records, embedder, batch_size=config.batch_size, should_cancel=args.should_cancel
    )
    manifest = build_manifest(records, corpus_manifest, MonographEvidenceSchema(), vectors)
    write_index_manifest(args.output, manifest)
    _print_json(
        {
            "wrote": str(args.output),
            "object_count": manifest.object_count,
            "products": manifest.products,
            "schema_hash": manifest.schema_hash,
            "vector_checksum": manifest.vector_checksum,
            "manifest_fingerprint": manifest.fingerprint,
        }
    )
    return 0


def _command_reconcile(args: argparse.Namespace) -> int:
    """Idempotently reconcile the live index against the manifest."""
    config = _env_index_config(args.batch_size)
    manifest = load_index_manifest(args.manifest)
    corpus_manifest, records = load_corpus(*_env_corpus_paths())
    if corpus_manifest.corpus_fingerprint != manifest.corpus_fingerprint:
        raise WeaviateIndexError(
            "index manifest corpus fingerprint disagrees with the live corpus; re-run 'index build'"
        )
    embedder = TEIEmbedder(
        config.embedding_base_url,
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    vectors = embed_corpus(
        records, embedder, batch_size=config.batch_size, should_cancel=args.should_cancel
    )
    manager = _manager(config, args.gateway_factory)
    try:
        report = manager.reconcile(
            manifest,
            records,
            vectors,
            prune=not args.no_prune,
            should_cancel=args.should_cancel,
        )
    finally:
        manager.close()
    _print_json(
        {
            "created_collection": report.created_collection,
            "upserted": report.upserted,
            "pruned": report.pruned,
            "verified_count": report.verified_count,
            "checksum_verified": report.checksum_verified,
            "schema_hash": report.schema_hash,
            "products": report.products,
            "manifest_fingerprint": manifest.fingerprint,
            "corpus_fingerprint": manifest.corpus_fingerprint,
        }
    )
    return 0


def _command_health(args: argparse.Namespace) -> int:
    """Print the fail-closed health snapshot; exit nonzero when not ready."""
    config = _env_index_config(None)
    manifest = load_index_manifest(args.manifest) if args.manifest is not None else None
    manager = _manager(config, args.gateway_factory)
    try:
        health = manager.health(manifest, probe_embedding=not args.no_probe)
    finally:
        manager.close()
    _print_json(health.model_dump(mode="json"))
    return 0 if health.ready else 1


def build_index_parser() -> argparse.ArgumentParser:
    """Build the ``index`` subcommand parser."""
    parser = argparse.ArgumentParser(prog="healthcare-rag index")
    parser.add_argument("--batch-size", type=int, default=None, help="embedding/upsert batch size")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest", help="print the deterministic pre-build view")
    manifest.set_defaults(handler=_command_manifest)

    build = subparsers.add_parser("build", help="embed the corpus and write the index manifest")
    build.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST_OUTPUT,
        help="manifest output path (default: artifacts/weaviate-index/manifest.json)",
    )
    build.set_defaults(handler=_command_build)

    reconcile = subparsers.add_parser(
        "reconcile", help="idempotent create/upsert/prune/verify against Weaviate"
    )
    reconcile.add_argument(
        "--manifest", type=Path, required=True, help="index manifest path (from 'index build')"
    )
    reconcile.add_argument(
        "--no-prune", action="store_true", help="skip the explicit prune of orphan objects"
    )
    reconcile.set_defaults(handler=_command_reconcile)

    health = subparsers.add_parser("health", help="fail-closed readiness snapshot")
    health.add_argument(
        "--manifest", type=Path, default=None, help="index manifest path (optional)"
    )
    health.add_argument(
        "--no-probe", action="store_true", help="skip the live embedding dimension probe"
    )
    health.set_defaults(handler=_command_health)

    return parser


def index_main(
    argv: Sequence[str] | None = None,
    *,
    should_cancel: Callable[[], bool] | None = None,
    gateway_factory: Callable[[WeaviateIndexConfig], WeaviateGateway] | None = None,
) -> int:
    """Run one index operator command; typed failures exit nonzero."""
    parser = build_index_parser()
    args = parser.parse_args(argv)
    args.should_cancel = should_cancel
    args.gateway_factory = gateway_factory
    try:
        return int(args.handler(args))
    except WeaviateIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: index operation cancelled", file=sys.stderr)
        return 130


if __name__ == "__main__":
    # Module dispatch: `python -m healthcare_rag.ingestion.cli index <cmd>`
    # routes to the index commands, `... ingest-monograph <args>` to the
    # optional Docling ingestion command; bare invocation keeps the legacy
    # migration command for the console script entry point.
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        raise SystemExit(index_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "ingest-monograph":
        from healthcare_rag.ingestion.ingest_cli import main as ingest_main

        raise SystemExit(ingest_main(sys.argv[2:]))
    main()
