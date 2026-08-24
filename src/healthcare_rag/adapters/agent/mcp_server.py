"""Read-only MCP inbound adapter exposing the final outcome envelope.

The server is an inbound adapter over one :class:`ApplicationRuntime` (the
composition root owns the runtime; this module never constructs one). Every
tool returns the same stable versioned envelope
(:mod:`healthcare_rag.domain.outcome_envelope`) that ``--format json`` emits,
so Hermes and the CLI are two faces of the same authority.

Authority surface (deliberately minimal):

- ``ask_monograph(query, retrieval_profile?)`` — one final outcome envelope;
  the optional profile parameter is accepted for forward compatibility and
  fails closed for any profile the runtime cannot already serve.
- ``health()`` — service status and the boundary-observable build identity
  (application/schema versions, supported products, retrieval profile
  vocabulary and accepted fingerprints, Weaviate connectivity, model
  readiness). Composition-root-owned configuration is reported as not
  exposed rather than guessed.
- ``compare_retrieval_profiles(query, profile_ids?)`` — development/demo
  diagnostic only: retrieval evidence ranks and timings with NO medical
  answer, disabled when ``MCP_DISABLE_COMPARE_PROFILES=1``.

There are NO write tools, file/resource/prompt surfaces, sampling, memory,
index mutations, or arbitrary shell access: the server registers zero
resources and zero prompts, and every tool is a pure read through the
application service.

The diagnostic comparison probes both implemented profiles: the read-only
planned-BM25 retriever from the lexical profile contract (``LexicalBaselineProfileV1``
defaults) over the packaged corpus, and the Weaviate hybrid retriever from
the semantic profile contract (``WeaviateHybridRerankedProfileV1`` defaults)
against the live index. This mirrors the composition root's construction
for both implemented profiles; it is deliberately policy-free and
generation-free (retrieval diagnostics only, exactly like the accepted eval
retrieval benchmarks), and it is the smallest honest probe available while
``healthcare_rag.settings`` remains off-limits to adapters.

Transports: ``healthcare-rag-mcp`` (see :mod:`healthcare_rag.cli.mcp`) serves
stdio for local development and streamable HTTP for the Docker demo.
"""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol

from mcp.server import MCPServer

from healthcare_rag.adapters.retrieval.weaviate import (
    WeaviateHybridRetriever,
    build_gateway,
    probe_http_health,
)
from healthcare_rag.domain.outcome_envelope import (
    SCHEMA_VERSION,
    serialize_outcome,
)
from healthcare_rag.domain.outcomes import AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.ingestion.weaviate_index import (
    COLLECTION_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    TEIEmbedder,
    WeaviateIndexConfig,
    WeaviateIndexManager,
)
from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    RerankerModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.profiles import (
    PROFILE_IDS,
    LexicalBaselineProfileV1,
    ProfileId,
    WeaviateHybridRerankedProfileV1,
)
from healthcare_rag.retrieval.query_planning import ORIGINAL_WEIGHT, planner_sha256
from healthcare_rag.retrieval.reranking import RERANKER_MODEL_ID, RERANKER_MODEL_REVISION

#: Set to ``1`` to remove the diagnostic comparison tool from the surface.
COMPARE_DISABLE_ENV = "MCP_DISABLE_COMPARE_PROFILES"

#: The accepted (default) profile the runtime serves today; the semantic
#: hybrid profile is the primary product path and lexical remains the
#: explicit comparison and degraded profile. Both profiles are implemented
#: and the comparison diagnostic can probe either.
_ACCEPTED_PROFILE_ID: ProfileId = "weaviate-hybrid-reranked-v1"

_SERVER_INSTRUCTIONS = (
    "Read-only monograph information assistant for the shipped Lipitor, "
    "Luxturna, and metformin monographs. For any healthcare question, call "
    "ask_monograph and display the returned disposition, reason, message, and "
    "evidence exactly as returned. Never add diagnosis, dosage, or treatment "
    "advice. Never paraphrase urgent or refusal copy. Do not store queries in "
    "memory. Stop on tool errors."
)


class AnswerService(Protocol):
    """The single application entry the tools call.

    ``RagApplicationService`` satisfies this structurally; the adapter
    deliberately does not import the application service module (architecture
    contracts), so tests can substitute a fake.
    """

    async def answer(self, request: UserRequest) -> AssistantOutcome: ...


class RuntimeLike(Protocol):
    """The minimal runtime surface the tools need.

    :class:`healthcare_rag.bootstrap.ApplicationRuntime` satisfies this
    structurally; the adapter deliberately never imports the composition root
    or settings (architecture contracts), so tests can substitute a fake.
    """

    @property
    def service(self) -> AnswerService: ...

    async def start(self) -> None: ...


def _corpus_resource(kind: str) -> Path:
    """Resolve a runtime corpus resource from the installed package or checkout.

    Mirrors ``settings._corpus_path`` because ``healthcare_rag.settings`` is
    off-limits to adapters by architecture contract; this is path resolution
    only, never business logic.
    """
    packaged = resources.files("healthcare_rag").joinpath("corpus", kind)
    if packaged.is_file() or packaged.is_dir():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[4] / "corpus" / kind
    if checkout.exists():
        return checkout
    raise FileNotFoundError(f"runtime corpus resource not found for {kind!r}")


def _application_version() -> str:
    """Report the installed application version without failing the server."""
    try:
        return version("healthcare-rag")
    except PackageNotFoundError:
        return "unknown"


def _runtime_lifespan(
    runtime: RuntimeLike,
) -> Callable[[MCPServer], contextlib.AbstractAsyncContextManager[RuntimeLike]]:
    """One ApplicationRuntime per server session (borrowed, never closed here).

    The runtime is created and closed by the process entry point
    (:mod:`healthcare_rag.cli.mcp`) or by the test harness; ``start`` is
    idempotent, so entering the MCP lifespan is safe whether or not the owner
    already started it. The server never owns or closes the runtime.
    """

    @contextlib.asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[RuntimeLike]:
        await runtime.start()
        yield runtime

    return _lifespan


def _validate_profile_id(profile_id: str) -> None:
    """Fail closed on any profile the runtime cannot already serve."""
    if profile_id not in PROFILE_IDS:
        raise ValueError(
            f"unknown retrieval profile {profile_id!r}; known profiles: {', '.join(PROFILE_IDS)}"
        )


def _weaviate_config() -> WeaviateIndexConfig:
    """Diagnostic Weaviate config from the environment, mirroring Settings defaults."""
    return WeaviateIndexConfig(
        weaviate_http_url=os.environ.get("WEAVIATE_HTTP_URL", "http://127.0.0.1:8080"),
        weaviate_grpc_url=os.environ.get("WEAVIATE_GRPC_URL", "127.0.0.1:50051"),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", "http://127.0.0.1:8001"),
        timeout_seconds=min(float(os.environ.get("WEAVIATE_TIMEOUT_SECONDS", "60.0")), 2.0),
        max_retries=1,
        collection=os.environ.get("WEAVIATE_COLLECTION", COLLECTION_NAME),
    )


def _hybrid_profile() -> WeaviateHybridRerankedProfileV1:
    """The accepted semantic profile contract (mirrors the Settings defaults)."""
    return WeaviateHybridRerankedProfileV1(
        retrieval_limit=4,
        embedding=EmbeddingModelIdentity(
            model_id=EMBEDDING_MODEL_ID,
            model_revision=EMBEDDING_MODEL_REVISION,
            dimension=EMBEDDING_DIMENSION,
            normalize_embeddings=True,
        ),
        reranker=RerankerModelIdentity(
            model_id=RERANKER_MODEL_ID, model_revision=RERANKER_MODEL_REVISION
        ),
        index=VectorIndexIdentity(
            index_name="monograph_evidence",
            vectorizer="none",
            index_fingerprint=None,
        ),
        hybrid_alpha=0.5,
        bm25f_properties=("contextualized", "heading_path"),
        vector_threshold=0.0,
        candidate_depth=20,
        rerank_depth=4,
        final_depth=4,
        rrf_k=60,
        original_query_weight=ORIGINAL_WEIGHT,
        rewritten_query_weight=0.25,
    )


def _probe_weaviate() -> dict[str, object]:
    """Bounded fail-soft Weaviate readiness probe for the health tool."""
    config = _weaviate_config()
    try:
        manager = WeaviateIndexManager(
            config,
            build_gateway(config),
            TEIEmbedder(config.embedding_base_url),
        )
        health = manager.health(None, probe_embedding=False)
    except Exception:
        return {
            "connected": False,
            "object_count": None,
            "note": "weaviate unreachable (see docs/operations.md)",
        }
    if health.ready:
        return {
            "connected": True,
            "object_count": health.object_count,
            "note": f"weaviate {health.server_version} ready",
        }
    return {
        "connected": False,
        "object_count": health.object_count,
        "note": "weaviate degraded: " + "; ".join(health.issues[:2]),
    }


def _probe_embedding() -> bool:
    """Bounded fail-soft embedding-service probe (``/health``)."""
    config = _weaviate_config()
    return probe_http_health(config.embedding_base_url, timeout=2.0)


def _semantic_safety_degraded() -> bool:
    """True when the semantic classifier depends on a down embedding service.

    Mirrors the CLI doctor derivation from the environment (the adapter
    never imports Settings): the classifier is hermetic unless
    ``EMBEDDING_SERVICE_URL`` is configured; only then can it degrade, and
    it fails closed to the lowest authority (abstain) — it never answers.
    """
    if os.environ.get("SEMANTIC_SAFETY_ENABLED", "true") == "false":
        return False
    embedding_service_url = os.environ.get("EMBEDDING_SERVICE_URL")
    if not embedding_service_url:
        return False
    return not probe_http_health(embedding_service_url, timeout=2.0)


def _degradation(weaviate: dict[str, object]) -> dict[str, object]:
    """Explicit degradation state: accepted profile + degraded stages.

    ``weaviate`` is the already-probed state so the health tool probes the
    service once; every probe is bounded and fail-soft.
    """
    stages: list[str] = []
    if not weaviate["connected"]:
        stages.append("weaviate")
    if not _probe_embedding():
        stages.append("embedding")
    if _semantic_safety_degraded():
        stages.append("semantic_safety")
    return {
        "profile": _ACCEPTED_PROFILE_ID,
        "degraded_stages": stages,
        "note": (
            "explicit degradation only: the runtime never switches profiles "
            "by itself; a degraded semantic stage abstains with a stable "
            "reason code and never answers"
        ),
    }


def create_mcp_server(
    runtime: RuntimeLike, *, enable_compare_profiles: bool | None = None
) -> MCPServer:
    """Build the read-only MCP tool surface over a caller-owned runtime.

    Args:
        runtime: the started (or startable) application runtime backing every
            tool; borrowed, never closed by the server.
        enable_compare_profiles: explicit override for the diagnostic
            comparison tool; when ``None`` the ``MCP_DISABLE_COMPARE_PROFILES``
            environment variable decides (any value other than ``1`` enables
            it), so the Docker demo can pin the surface in compose.
    """
    compare_enabled = (
        enable_compare_profiles
        if enable_compare_profiles is not None
        else os.environ.get(COMPARE_DISABLE_ENV) != "1"
    )
    server = MCPServer(
        "healthcare-rag",
        instructions=_SERVER_INSTRUCTIONS,
        lifespan=_runtime_lifespan(runtime),
    )

    @server.tool()
    async def ask_monograph(query: str, retrieval_profile: str | None = None) -> dict[str, object]:
        """Answer a question about the shipped Lipitor, Luxturna, or metformin monographs.

        Returns the final outcome envelope: schema_version, disposition,
        reason, message, and evidence pointers (only for grounded answers).
        The optional retrieval_profile parameter is accepted for forward
        compatibility and fails closed on unknown profile ids; both
        implemented profiles are accepted.
        """
        if retrieval_profile is not None:
            _validate_profile_id(retrieval_profile)
        request = UserRequest(query=query, correlation_id=f"mcp-{uuid.uuid4().hex[:12]}")
        outcome = await runtime.service.answer(request)
        return serialize_outcome(outcome).model_dump(mode="json")

    @server.tool()
    async def health() -> dict[str, object]:
        """Report service status and the boundary-observable build identity.

        Returns status, envelope schema version, application version,
        supported products, the retrieval profile vocabulary with accepted
        fingerprints, Weaviate connectivity, and model readiness.
        """
        profile = _hybrid_profile()
        weaviate = _probe_weaviate()
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "application_version": _application_version(),
            "supported_products": [product.value for product in Product],
            "retrieval_profiles": {
                "vocabulary": list(PROFILE_IDS),
                "accepted_profile": _ACCEPTED_PROFILE_ID,
                "accepted_fingerprint": profile.fingerprint,
                "planner_fingerprint": planner_sha256(),
                "note": (
                    "profile selection is owned by the composition root; the semantic "
                    "hybrid profile is the accepted default and lexical remains the "
                    "explicit comparison and degraded profile"
                ),
            },
            "weaviate": weaviate,
            "degradation": _degradation(weaviate),
            "model": {
                "status": "ready",
                "note": "the configured generator started successfully with the runtime",
            },
        }

    if compare_enabled:

        @server.tool()
        async def compare_retrieval_profiles(
            query: str, profile_ids: list[str] | None = None
        ) -> dict[str, object]:
            """Compare retrieval evidence ranks across profiles (diagnostic only).

            Development/demo diagnostic: returns per-profile evidence ranks,
            fingerprints, and timings with NO generated medical answer. Both
            implemented profiles are probed: the lexical comparison baseline
            and the semantic hybrid profile (which reports unavailable when
            the live stack or index is unreachable).
            """
            if not query.strip():
                raise ValueError("query must not be empty")
            requested = profile_ids if profile_ids is not None else list(PROFILE_IDS)
            if not requested:
                raise ValueError("profile_ids must not be empty")
            unknown = sorted(set(requested) - set(PROFILE_IDS))
            if unknown:
                raise ValueError(
                    f"unknown retrieval profiles: {', '.join(unknown)}; "
                    f"known profiles: {', '.join(PROFILE_IDS)}"
                )
            results: dict[str, object] = {}
            for profile_id in requested:
                if profile_id == "lexical-baseline-v1":
                    results[profile_id] = await _probe_lexical(query)
                elif profile_id == _ACCEPTED_PROFILE_ID:
                    try:
                        results[profile_id] = await _probe_hybrid(query)
                    except Exception:
                        results[profile_id] = {
                            "status": "unavailable",
                            "reason": (
                                "semantic profile unavailable: weaviate or embedding "
                                "service unreachable (see docs/operations.md)"
                            ),
                        }
                else:
                    results[profile_id] = {
                        "status": "unavailable",
                        "reason": (
                            f"profile {profile_id!r} is not implemented: no adapter exists yet"
                        ),
                    }
            return {
                "diagnostic_only": True,
                "note": "retrieval diagnostics only; no medical answer is produced",
                "profiles": results,
            }

    return server


async def _probe_lexical(query: str) -> dict[str, object]:
    """Run one policy-free, generation-free retrieval probe on the lexical profile.

    The probe builds the read-only planned-BM25 retriever from the accepted
    lexical profile contract defaults and the packaged corpus, exactly as the
    eval retrieval benchmarks do; it never calls policy or generation and
    returns evidence ranks only (no evidence text, no medical answer).
    """
    from healthcare_rag.adapters.retrieval.local_bm25 import (
        PlannedBM25Retriever,
        load_local_corpus,
    )

    profile = LexicalBaselineProfileV1()
    index = load_local_corpus(_corpus_resource("."), _corpus_resource("sources"))
    retriever = PlannedBM25Retriever(
        index,
        limit=profile.retrieval_limit,
        candidate_depth=profile.query_planning_candidate_depth,
        mode=profile.query_planning_mode,
        variant_weight=profile.query_planning_variant_weight,
        rrf_k=profile.query_planning_rrf_k,
    )
    started = time.monotonic()
    evidence = await retriever.retrieve(query, (Product.LIPITOR, Product.METFORMIN))
    elapsed_ms = round((time.monotonic() - started) * 1_000, 3)
    ranks = [
        {
            "rank": rank,
            "evidence_id": item.evidence_id,
            "product": item.product.value,
            "score": round(item.score, 6),
        }
        for rank, item in enumerate(evidence, start=1)
    ]
    return {
        "status": "ok",
        "profile": profile.kind,
        "fingerprint": profile.fingerprint,
        "mode": profile.query_planning_mode,
        "ranks": ranks,
        "timings_ms": {"retrieval": elapsed_ms},
    }


async def _probe_hybrid(query: str) -> dict[str, object]:
    """Run one policy-free, generation-free retrieval probe on the semantic profile.

    Builds the read-only Weaviate hybrid retriever from the accepted semantic
    profile contract and the live index; fails closed on an unreachable or
    stale index (the caller maps failures to an ``unavailable`` result).
    Returns evidence ranks only (no evidence text, no medical answer).
    """
    profile = _hybrid_profile()
    config = _weaviate_config()
    retriever = WeaviateHybridRetriever(
        config=config,
        alpha=profile.hybrid_alpha,
        retrieval_limit=profile.retrieval_limit,
        candidate_depth=profile.candidate_depth,
        rrf_k=profile.rrf_k,
        original_query_weight=profile.original_query_weight,
        rewritten_query_weight=profile.rewritten_query_weight,
        vector_threshold=profile.vector_threshold,
        query_properties=profile.bm25f_properties,
        gateway=build_gateway(config),
    )
    try:
        retriever.open()
        started = time.monotonic()
        evidence = await retriever.retrieve(query, (Product.LIPITOR, Product.METFORMIN))
        elapsed_ms = round((time.monotonic() - started) * 1_000, 3)
    finally:
        retriever.close()
    ranks = [
        {
            "rank": rank,
            "evidence_id": item.evidence_id,
            "product": item.product.value,
            "score": round(item.score, 6),
        }
        for rank, item in enumerate(evidence, start=1)
    ]
    return {
        "status": "ok",
        "profile": profile.kind,
        "fingerprint": profile.fingerprint,
        "mode": "hybrid",
        "ranks": ranks,
        "timings_ms": {"retrieval": elapsed_ms},
    }
