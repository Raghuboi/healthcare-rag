"""One-command public index command: load, create-or-reconcile, embed, upsert/prune, verify.

``healthcare-rag index`` is the single operator command for the semantic
Weaviate index (host Python; no app or model containers). One invocation
performs, in order:

1. **load** — the canonical corpus (``DATA_DIR``/``DOCS_DIR`` or the packaged
   corpus) is loaded and validated; a missing or stale corpus fails closed.
2. **create-or-reconcile** — the pinned index manifest is resolved: an
   existing manifest whose corpus fingerprint agrees is reused; a missing,
   stale, or ``--reset``-forced manifest is rebuilt from a fresh embedding.
3. **embed-if-capable** — the embedding service (``EMBEDDING_BASE_URL``) is
   probed for readiness and the pinned model identity; an unreachable or
   wrong-model service fails closed with an actionable message before any
   write. When capable, the whole corpus is embedded in canonical order.
4. **upsert-prune** — the Weaviate collection is created if missing (or
   verified against the canonical schema) and reconciled: idempotent
   UUIDv5 upsert, then an explicit prune of orphaned or duplicated objects.
5. **count+identity verify** — reconcile finishes with a strict
   verification (object count, per-product parity, evidence-ID identity,
   UUID identity, and the live vector checksum against the manifest); any
   mismatch is a typed nonzero exit, never partial state.

Output is concise text by default (``--format json`` for machines). The
exit code is 0 only when every step above verified; typed index failures
exit 1, usage/configuration errors exit 2, and interruption exits 130.
Diagnostics stay with ``healthcare-rag doctor``; this command only reports
what it built and verified.

The low-level per-step operator commands that previously lived in
``healthcare_rag.ingestion.cli`` are gone; this command is the public
one-step surface reviewers and the demo path use.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from healthcare_rag.adapters.retrieval.weaviate import build_gateway
from healthcare_rag.cli.health import _EMBEDDING_IDENTITIES
from healthcare_rag.ingestion.models import ChunkRecord, CorpusManifest
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_MODEL_ID,
    EmbeddingServiceError,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateIndexManager,
    WeaviateIndexManifest,
    build_manifest,
    embed_corpus,
    load_corpus,
    load_index_manifest,
    write_index_manifest,
)
from healthcare_rag.settings import Settings

logger = logging.getLogger("healthcare_rag.cli")

#: Default pinned manifest location (repo-relative; the same default the
#: low-level index operator commands use).
DEFAULT_MANIFEST_OUTPUT = Path("artifacts/weaviate-index/manifest.json")


def _corpus_paths(settings: Settings) -> tuple[Path, Path]:
    """Resolve the canonical corpus root and monograph directory from settings."""
    return settings.data_dir, settings.docs_dir


def _probe_embedding(embedder: TEIEmbedder, base_url: str) -> str | None:
    """Fail closed unless the embedding service is ready with the pinned model.

    Returns the reported model id, or raises :class:`EmbeddingServiceError`
    with an actionable message when the service is unreachable or serves a
    model outside the pinned identities.
    """
    try:
        info = embedder.info()
    except WeaviateIndexError as error:
        raise EmbeddingServiceError(
            f"embedding service unreachable at {base_url}; start the embedding "
            "service and re-run 'index' (the runtime fails closed without it)"
        ) from error
    model_id = str(info.get("model_id", "")) or None
    if model_id not in _EMBEDDING_IDENTITIES:
        raise EmbeddingServiceError(
            f"embedding service reports model {model_id!r}; expected one of "
            f"{_EMBEDDING_IDENTITIES!r} (pin: {EMBEDDING_MODEL_ID})"
        )
    return model_id


def _resolve_manifest(
    manifest_path: Path,
    corpus_manifest: CorpusManifest,
    records: Sequence[ChunkRecord],
    schema: MonographEvidenceSchema,
    vectors: Sequence[Sequence[float]],
    *,
    reset: bool,
) -> tuple[WeaviateIndexManifest, bool]:
    """Reuse the pinned manifest or rebuild it (missing, stale, or ``--reset``).

    Returns ``(manifest, rebuilt)`` where ``rebuilt`` is True when the
    manifest was written in this run. A manifest whose corpus fingerprint
    disagrees with the live corpus is treated as stale and rebuilt, so the
    repair path never reconciles against the wrong corpus.
    """
    if manifest_path.is_file() and not reset:
        manifest = load_index_manifest(manifest_path)
        if manifest.corpus_fingerprint == corpus_manifest.corpus_fingerprint:
            return manifest, False
    return build_manifest(records, corpus_manifest, schema, vectors), True


def run_index(
    *,
    reset: bool,
    manifest_path: Path,
    config: WeaviateIndexConfig,
    data_dir: Path,
    docs_dir: Path,
    gateway_factory: Callable[[WeaviateIndexConfig], WeaviateGateway] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """Run one end-to-end index operation; typed failures raise.

    Every step fails closed: a missing/stale corpus, an unreachable or
    wrong-model embedding service, a checksum/schema/count/identity
    mismatch, or a cancelled run raises a typed
    :class:`healthcare_rag.ingestion.weaviate_index.WeaviateIndexError`
    before any partial state is reported. Returns the concise result payload
    (metadata only; no corpus content).
    """
    corpus_manifest, records = load_corpus(data_dir, docs_dir)
    embedder = TEIEmbedder(
        config.embedding_base_url,
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    embedding_model_id = _probe_embedding(embedder, config.embedding_base_url)
    vectors = embed_corpus(
        records, embedder, batch_size=config.batch_size, should_cancel=should_cancel
    )
    manifest, rebuilt = _resolve_manifest(
        manifest_path,
        corpus_manifest,
        records,
        MonographEvidenceSchema(),
        vectors,
        reset=reset,
    )
    factory = gateway_factory if gateway_factory is not None else build_gateway
    manager = WeaviateIndexManager(config, factory(config), embedder)
    try:
        report = manager.reconcile(
            manifest, records, vectors, prune=True, should_cancel=should_cancel
        )
    finally:
        manager.close()
    if rebuilt:
        # Publish the manifest only after the live collection passed count,
        # identity, schema, and vector-checksum verification. A failed write
        # never leaves a manifest claiming a partial index is ready.
        write_index_manifest(manifest_path, manifest)
    return {
        "status": "ok",
        "collection": config.collection,
        "created_collection": report.created_collection,
        "upserted": report.upserted,
        "pruned": report.pruned,
        "verified_count": report.verified_count,
        "checksum_verified": report.checksum_verified,
        "schema_hash": report.schema_hash,
        "products": dict(report.products),
        "corpus_fingerprint": corpus_manifest.corpus_fingerprint,
        "index_fingerprint": manifest.fingerprint,
        "manifest": str(manifest_path),
        "reset": reset,
        "rebuilt_manifest": rebuilt,
        "embedding_model_id": embedding_model_id,
    }


def _render(payload: dict[str, object]) -> str:
    """Concise human rendering of the verified index state (metadata only)."""
    raw_products = payload["products"]
    products_by_key = raw_products if isinstance(raw_products, dict) else {}
    products = ", ".join(f"{key}={value}" for key, value in sorted(products_by_key.items()))
    lines = [
        f"index: {payload['status']} (collection {payload['collection']}, "
        f"rebuilt_manifest={payload['rebuilt_manifest']}, reset={payload['reset']})",
        f"upserted: {payload['upserted']} pruned: {payload['pruned']}",
        f"verified: {payload['verified_count']} checksum_verified: {payload['checksum_verified']}",
        f"products: {products}",
        f"corpus_fingerprint: {payload['corpus_fingerprint']}",
        f"index_fingerprint: {payload['index_fingerprint']}",
        f"manifest: {payload['manifest']}",
        f"embedding_model_id: {payload['embedding_model_id']}",
    ]
    return "\n".join(lines)


def _emit(payload: dict[str, object], output_format: str) -> None:
    """Print the payload in the requested format (text default, sorted JSON)."""
    if output_format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_render(payload))


def build_parser() -> argparse.ArgumentParser:
    """Build the one-command ``index`` parser (``--reset`` rebuilds first)."""
    parser = argparse.ArgumentParser(
        prog="healthcare-rag index",
        description=(
            "One-command Weaviate index: load, create-or-reconcile, embed, "
            "upsert/prune, and count+identity verify the canonical corpus."
        ),
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="rebuild the pinned index manifest from the corpus before reconciling",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="index manifest path (default: $WEAVIATE_INDEX_MANIFEST or artifacts/weaviate-index/manifest.json)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="embedding/upsert batch size (default: the index config batch size)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="output format: concise text (default) or the sorted JSON payload",
    )
    return parser


def _index_config(batch_size: int | None) -> WeaviateIndexConfig:
    """The operator index config: env endpoints, index-tooling timeouts.

    Mirrors the documented index environment (``WEAVIATE_HTTP_URL`` /
    ``WEAVIATE_GRPC_URL`` / ``EMBEDDING_BASE_URL`` with host-loopback
    defaults). The index-tooling defaults (60s embedding timeout, batch 8)
    apply here, not the runtime per-query timeout: embedding a whole corpus
    is a batch operation, and an 8s query budget would fail under load.
    """
    config = WeaviateIndexConfig(
        weaviate_http_url=os.environ.get("WEAVIATE_HTTP_URL", "http://127.0.0.1:8080"),
        weaviate_grpc_url=os.environ.get("WEAVIATE_GRPC_URL", "127.0.0.1:50051"),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", "http://127.0.0.1:8001"),
    )
    if batch_size is not None:
        config = config.model_copy(update={"batch_size": batch_size})
    return config


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one-command index; 0 = verified, 1 = typed index failure, 2 = usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings()
    config = _index_config(args.batch_size)
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else (
            settings.weaviate_index_manifest
            if settings.weaviate_index_manifest is not None
            else DEFAULT_MANIFEST_OUTPUT
        )
    )
    try:
        payload = run_index(
            reset=args.reset,
            manifest_path=manifest_path,
            config=config,
            data_dir=settings.data_dir,
            docs_dir=settings.docs_dir,
        )
    except WeaviateIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: index operation cancelled", file=sys.stderr)
        return 130
    _emit(payload, args.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
