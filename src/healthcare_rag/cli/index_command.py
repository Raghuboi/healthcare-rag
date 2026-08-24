"""One-command public index command: load, create-or-reconcile, upsert/prune, verify.

``healthcare-rag index`` is the single operator command for the Weaviate
index (host Python; no app or model containers). One invocation performs,
in order:

1. **mode resolution** — ``--mode auto|lexical|hybrid`` (default ``auto``):
   ``auto`` runs a bounded embedder probe at startup and selects the
   ``hybrid`` index when the embedding service is available, otherwise the
   ``lexical`` index (Weaviate BM25, no vectors, no embedding service) and
   reports the machine-readable degradation reason; ``lexical`` never
   contacts an embedding service; ``hybrid`` requires the embedding
   service and fails closed (exit 1) when it is down or wrong.
2. **load** — the canonical corpus (``DATA_DIR``/``DOCS_DIR`` or the
   packaged corpus) is loaded and validated; a missing or stale corpus
   fails closed.
3. **create-or-reconcile** — the pinned index manifest is resolved: an
   existing manifest whose corpus fingerprint AND mode agree with this run
   is reused; a missing, stale, mode-mismatched, or ``--reset``-forced
   manifest is rebuilt from the corpus (embedding the corpus first in
   hybrid mode).
4. **embed-if-capable** — hybrid mode probes the embedding service
   (``EMBEDDING_BASE_URL``) for readiness and the pinned model identity and
   embeds the whole corpus in canonical order; an unreachable or
   wrong-model service fails closed with an actionable message before any
   write. Lexical mode skips this step entirely (no network to the
   embedding service, no vectors).
5. **upsert-prune** — the Weaviate collection is created if missing (or
   verified against the canonical schema) and reconciled: idempotent
   UUIDv5 upsert (objects carry vectors in hybrid mode, ``vector=None`` in
   lexical mode), then an explicit prune of orphaned or duplicated objects.
6. **count+identity verify** — reconcile finishes with a strict
   verification (object count, per-product parity, evidence-ID identity,
   UUID identity; hybrid also verifies the live vector checksum against
   the manifest, lexical verifies vector absence and canonical property
   identity); any mismatch is a typed nonzero exit, never partial state.
   The manifest is written only after this verification passes.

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
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from healthcare_rag.adapters.retrieval.weaviate import build_gateway
from healthcare_rag.ingestion.models import ChunkRecord, CorpusManifest
from healthcare_rag.ingestion.weaviate_index import (
    EmbeddingServiceError,
    IndexMode,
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
from healthcare_rag.retrieval.capabilities import REASON_EMBEDDING_UNHEALTHY
from healthcare_rag.settings import Settings

logger = logging.getLogger("healthcare_rag.cli")

#: Default pinned manifest location (repo-relative; the same default the
#: low-level index operator commands use).
DEFAULT_MANIFEST_OUTPUT = Path("artifacts/weaviate-index/manifest.json")

#: Bounded startup probe budget for ``--mode auto``: a short timeout and a
#: single retry (mirrors the fail-soft doctor probe), so an unreachable
#: embedding service never blocks the lexical fallback for long.
_AUTO_PROBE_TIMEOUT_SECONDS = 5.0
_AUTO_PROBE_MAX_RETRIES = 1


def _corpus_paths(settings: Settings) -> tuple[Path, Path]:
    """Resolve the canonical corpus root and monograph directory from settings."""
    return settings.data_dir, settings.docs_dir


def _probe_embedding(embedder: TEIEmbedder, base_url: str, expected_model_id: str) -> str | None:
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
            "service for hybrid indexing or use --mode lexical"
        ) from error
    model_id = str(info.get("model_id", "")) or None
    if model_id != expected_model_id:
        raise EmbeddingServiceError("embedding service reports an unexpected model identity")
    return model_id


def _probe_embedding_bounded(embedder: TEIEmbedder, expected_model_id: str) -> str | None:
    """Bounded startup capability probe for ``--mode auto`` (never raises).

    Returns the pinned model id when the embedding service answers with an
    accepted identity, or ``None`` when the service is unreachable, wrong,
    or otherwise unavailable — the caller then selects the lexical index.
    Bounded by design: the caller constructs the embedder with a short
    timeout and a single retry, so a down service never blocks startup for
    more than a few seconds.
    """
    try:
        info = embedder.info()
    except WeaviateIndexError:
        return None
    model_id = str(info.get("model_id", "")) or None
    if model_id != expected_model_id:
        return None
    return model_id


def _resolve_manifest(
    manifest_path: Path,
    corpus_manifest: CorpusManifest,
    records: Sequence[ChunkRecord],
    schema: MonographEvidenceSchema,
    vectors: Sequence[Sequence[float]],
    *,
    mode: IndexMode,
    reset: bool,
) -> tuple[WeaviateIndexManifest, bool]:
    """Reuse the pinned manifest or rebuild it (missing, stale, mode-mismatched, or ``--reset``).

    Returns ``(manifest, rebuilt)`` where ``rebuilt`` is True when the
    manifest was written in this run. A manifest whose corpus fingerprint
    disagrees with the live corpus is treated as stale and rebuilt, so the
    repair path never reconciles against the wrong corpus; a manifest whose
    mode disagrees with this run is also rebuilt, so a lexical manifest
    never silently serves a hybrid run (or vice versa).
    """
    if manifest_path.is_file() and not reset:
        manifest = load_index_manifest(manifest_path)
        if (
            manifest.corpus_fingerprint == corpus_manifest.corpus_fingerprint
            and manifest.mode == mode
        ):
            return manifest, False
    return build_manifest(records, corpus_manifest, schema, vectors, mode=mode), True


def run_index(
    *,
    mode: IndexMode,
    embedding_available: bool,
    reset: bool,
    manifest_path: Path,
    config: WeaviateIndexConfig,
    data_dir: Path,
    docs_dir: Path,
    degradation: str | None = None,
    gateway_factory: Callable[[WeaviateIndexConfig], WeaviateGateway] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """Run one end-to-end index operation; typed failures raise.

    ``mode`` is the resolved index mode (``lexical`` or ``hybrid``) and
    ``embedding_available`` the startup embedding-capability decision made
    by the caller — this operation never switches modes mid-run. Hybrid
    mode requires ``embedding_available`` AND a live, pinned embedding
    service (probed and re-verified here); any miss raises
    :class:`EmbeddingServiceError` before a write. Lexical mode never
    contacts the embedding service: no probe, no embedding, ``vector=None``
    objects, and a manifest with no embedding identity or vector checksum.

    Every step fails closed: a missing/stale corpus, an unreachable or
    wrong-model embedding service, a checksum/schema/count/identity
    mismatch, or a cancelled run raises a typed
    :class:`healthcare_rag.ingestion.weaviate_index.WeaviateIndexError`
    before any partial state is reported, and the manifest is written only
    after the live verification passes. Returns the concise result payload
    (metadata only; no corpus content).
    """
    if mode == "hybrid" and not embedding_available:
        raise EmbeddingServiceError(
            "hybrid index mode requires a verified embedding service; start the "
            "embedding service or run with --mode lexical"
        )
    base_url = config.embedding_base_url
    if mode == "hybrid" and base_url is None:
        raise EmbeddingServiceError(
            "hybrid index mode requires a configured embedding service; "
            "set EMBEDDING_BASE_URL or run with --mode lexical"
        )
    corpus_manifest, records = load_corpus(data_dir, docs_dir)
    embedder = TEIEmbedder(
        # Inert in lexical mode: the embedding service is never contacted.
        base_url or "http://127.0.0.1:8001",
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    if mode == "hybrid":
        embedding_model_id = _probe_embedding(
            embedder, base_url or "http://127.0.0.1:8001", config.embedding_reported_model_id
        )
        vectors = embed_corpus(
            records, embedder, batch_size=config.batch_size, should_cancel=should_cancel
        )
    else:
        embedding_model_id = None
        vectors = ()
    manifest, rebuilt = _resolve_manifest(
        manifest_path,
        corpus_manifest,
        records,
        MonographEvidenceSchema(),
        vectors,
        mode=mode,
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
        # identity, schema, and (hybrid) vector-checksum verification. A
        # failed write never leaves a manifest claiming a partial index is
        # ready.
        write_index_manifest(manifest_path, manifest)
    return {
        "status": "ok",
        "mode": mode,
        "embedding_available": embedding_available,
        "degradation": degradation,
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
    mode = str(payload["mode"])
    checksum_line = (
        f"verified: {payload['verified_count']} checksum_verified: {payload['checksum_verified']}"
        if mode == "hybrid"
        else f"verified: {payload['verified_count']} retrieval: bm25"
    )
    lines = [
        f"index: {payload['status']} (collection {payload['collection']}, mode={mode}, "
        f"rebuilt_manifest={payload['rebuilt_manifest']}, reset={payload['reset']})",
        f"upserted: {payload['upserted']} pruned: {payload['pruned']}",
        checksum_line,
        f"products: {products}",
        f"corpus_fingerprint: {payload['corpus_fingerprint']}",
        f"index_fingerprint: {payload['index_fingerprint']}",
        f"manifest: {payload['manifest']}",
        f"embedding_model_id: {payload['embedding_model_id']}",
        f"mode: {mode}",
    ]
    degradation = payload.get("degradation")
    if degradation is not None:
        lines.append(f"degradation: {degradation}")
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
            "One-command Weaviate index: load, create-or-reconcile, "
            "upsert/prune, and count+identity verify the canonical corpus "
            "in hybrid (semantic) or lexical (BM25) mode."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "lexical", "hybrid"),
        default="auto",
        help=(
            "index mode: auto (default) probes the embedding service with a "
            "bounded startup probe and selects hybrid when it is available, "
            "otherwise lexical; lexical builds the sparse-only BM25 index "
            "without any embedding service; hybrid requires the embedding "
            "service and fails closed (exit 1) when it is down or wrong"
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


def _index_config(batch_size: int | None, settings: Settings) -> WeaviateIndexConfig:
    """The operator index config: env endpoints, index-tooling timeouts.

    Mirrors the documented index environment (``WEAVIATE_HTTP_URL`` /
    ``WEAVIATE_GRPC_URL`` / ``EMBEDDING_BASE_URL`` with host-loopback
    defaults). The index-tooling defaults (60s embedding timeout, batch 8)
    apply here, not the runtime per-query timeout: embedding a whole corpus
    is a batch operation, and an 8s query budget would fail under load.
    """
    config = settings.build_weaviate_index_config().model_copy(
        update={"timeout_seconds": 60.0, "max_retries": 3}
    )
    if batch_size is not None:
        config = config.model_copy(update={"batch_size": batch_size})
    return config


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one-command index; 0 = verified, 1 = typed index failure, 2 = usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings()
    config = _index_config(args.batch_size, settings)
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else (
            settings.weaviate_index_manifest
            if settings.weaviate_index_manifest is not None
            else DEFAULT_MANIFEST_OUTPUT
        )
    )
    if args.mode == "lexical":
        # Explicit lexical: never contact the embedding service.
        mode: IndexMode = "lexical"
        embedding_available = False
        degradation: str | None = None
    elif args.mode == "hybrid":
        # Explicit hybrid: the strict reference path; run_index probes the
        # service and fails closed (exit 1) when it is down or wrong.
        mode = "hybrid"
        embedding_available = True
        degradation = None
    else:
        # Auto: one bounded startup probe decides the mode once — hybrid
        # when the embedding service is available, otherwise lexical with
        # the machine-readable degradation reason. No mid-operation switch.
        # A blank/unset EMBEDDING_BASE_URL selects lexical without probing.
        if config.embedding_base_url is None:
            mode = "lexical"
            embedding_available = False
            degradation = REASON_EMBEDDING_UNHEALTHY
        else:
            probe = TEIEmbedder(
                config.embedding_base_url,
                max_retries=_AUTO_PROBE_MAX_RETRIES,
                timeout=_AUTO_PROBE_TIMEOUT_SECONDS,
            )
            if _probe_embedding_bounded(probe, settings.embedding_reported_model_id) is None:
                mode = "lexical"
                embedding_available = False
                degradation = REASON_EMBEDDING_UNHEALTHY
            else:
                mode = "hybrid"
                embedding_available = True
                degradation = None
    try:
        payload = run_index(
            mode=mode,
            embedding_available=embedding_available,
            degradation=degradation,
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
