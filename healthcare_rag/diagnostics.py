"""Content-free diagnostics for the startup-resolved runtime plan."""

from __future__ import annotations

from typing import Literal

from pydantic import TypeAdapter

from healthcare_rag.application.errors import RetrievalUnavailableError
from healthcare_rag.config import (
    REASON_TIMEOUT_LADDER_VIOLATION,
    CapabilityPlan,
    CapabilityProbe,
    CapabilityResolutionError,
    Settings,
    TimeoutLadderError,
    load_degradation_config,
    resolve_capability_plan,
    validate_timeout_ladder,
)
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity, RerankerModelIdentity
from healthcare_rag.retrieval.embedding import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    TEIEmbedder,
)
from healthcare_rag.retrieval.index import load_local_corpus
from healthcare_rag.retrieval.indexing import (
    MonographEvidenceSchema,
    WeaviateIndexError,
)
from healthcare_rag.retrieval.ranking import (
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    HttpRerankClient,
    flashrank_ready,
)
from healthcare_rag.retrieval.weaviate import build_gateway
from healthcare_rag.wire import MODEL_ID

CheckStatus = Literal["ok", "degraded", "unavailable"]


class HealthCheck(StrictModel):
    """One metadata-only dependency check."""

    status: CheckStatus
    detail: str
    object_count: int | None = None
    model_id: str | None = None


class HealthPayload(StrictModel):
    """Stable doctor/healthz payload with no queries, evidence, or secrets."""

    schema_version: Literal["2.1"] = "2.1"
    model_id: str
    app_mode: Literal["auto", "reference"]
    ready: bool
    answer_ready: bool
    plan: CapabilityPlan | None
    degraded_stages: tuple[str, ...]
    reasons: tuple[str, ...]
    corpus_fingerprint: str | None
    document_count: int | None
    checks: dict[str, HealthCheck]


_HEALTH_ADAPTER = TypeAdapter(HealthPayload)


def parse_health_payload(payload: object) -> HealthPayload:
    """Strictly parse an untrusted health payload."""
    return _HEALTH_ADAPTER.validate_python(payload)


def _embedding_check(settings: Settings) -> tuple[bool, HealthCheck]:
    if settings.embedding_base_url is None:
        return False, HealthCheck(status="unavailable", detail="not-configured")
    client = TEIEmbedder(
        settings.embedding_base_url,
        max_retries=0,
        timeout=min(settings.weaviate_timeout_seconds, 2.0),
    )
    try:
        model_id = str(client.info().get("model_id", ""))
    except WeaviateIndexError:
        return False, HealthCheck(status="unavailable", detail="endpoint-unreachable")
    if model_id != settings.embedding_reported_model_id:
        return False, HealthCheck(
            status="unavailable", detail="model-identity-mismatch", model_id=model_id or None
        )
    return True, HealthCheck(status="ok", detail="pinned-model", model_id=model_id)


def _index_check(
    settings: Settings, corpus_fingerprint: str, count: int
) -> tuple[bool, bool, HealthCheck]:
    """Return sparse readiness, hybrid compatibility, and safe diagnostics."""
    try:
        manifest = settings.weaviate_manifest()
    except WeaviateIndexError:
        manifest = None
    expected = (
        manifest.object_count
        if manifest is not None and manifest.corpus_fingerprint == corpus_fingerprint
        else count
    )
    gateway = None
    try:
        gateway = build_gateway(settings.build_weaviate_index_config())
        config = settings.build_weaviate_index_config()
        sparse_ready = (
            gateway.is_ready()
            and gateway.collection_exists(config.collection)
            and MonographEvidenceSchema().matches_server(
                gateway.collection_config(config.collection)
            )
            and gateway.count_objects() == expected
        )
    except Exception:
        sparse_ready = False
    finally:
        if gateway is not None:
            gateway.close()
    hybrid_ready = (
        sparse_ready
        and manifest is not None
        and manifest.mode == "hybrid"
        and manifest.corpus_fingerprint == corpus_fingerprint
    )
    if hybrid_ready:
        check = HealthCheck(status="ok", detail="hybrid-manifest", object_count=expected)
    elif sparse_ready:
        check = HealthCheck(status="degraded", detail="bm25-ready", object_count=expected)
    else:
        check = HealthCheck(status="unavailable", detail="collection-unavailable")
    return sparse_ready, hybrid_ready, check


def _reranker_check(settings: Settings) -> tuple[bool, bool, HealthCheck]:
    configured = settings.reranker_base_url is not None
    external_healthy = False
    if configured:
        try:
            HttpRerankClient(
                settings.reranker_base_url or "",
                timeout=settings.reranker_timeout_seconds,
                max_retries=0,
            ).health()
            external_healthy = True
        except RetrievalUnavailableError:
            external_healthy = False
    local = flashrank_ready(settings.flashrank_model, settings.flashrank_cache_dir)
    if external_healthy:
        check = HealthCheck(status="ok", detail="external")
    elif local:
        check = HealthCheck(status="degraded" if configured else "ok", detail="local-flashrank")
    else:
        check = HealthCheck(status="unavailable", detail="no-learned-reranker")
    return external_healthy, local, check


def _unready_payload(
    settings: Settings,
    *,
    reasons: tuple[str, ...],
    checks: dict[str, HealthCheck],
) -> HealthPayload:
    """A typed not-ready payload with no plan (content-free, no probes)."""
    return HealthPayload(
        app_mode=settings.app_mode,
        model_id=MODEL_ID,
        ready=False,
        answer_ready=False,
        plan=None,
        degraded_stages=(),
        reasons=reasons,
        corpus_fingerprint=None,
        document_count=None,
        checks=checks,
    )


def build_health_payload(settings: Settings) -> HealthPayload:
    """Build the doctor payload for one runtime."""
    checks: dict[str, HealthCheck] = {}
    # Same invariant the runtime enforces at startup: never report ready when ask fails closed.
    try:
        validate_timeout_ladder(settings, load_degradation_config())
    except TimeoutLadderError:
        checks["config"] = HealthCheck(status="unavailable", detail="timeout-ladder-violation")
        return _unready_payload(settings, reasons=(REASON_TIMEOUT_LADDER_VIOLATION,), checks=checks)
    try:
        index = load_local_corpus(settings.data_dir, settings.docs_dir)
    except Exception:
        checks["corpus"] = HealthCheck(status="unavailable", detail="corpus-invalid")
        return _unready_payload(settings, reasons=("corpus-invalid",), checks=checks)
    count = len(index.documents)
    checks["corpus"] = HealthCheck(status="ok", detail="validated", object_count=count)
    embedding_healthy, checks["embedding"] = _embedding_check(settings)
    sparse_ready, hybrid_ready, checks["index"] = _index_check(
        settings, index.corpus_fingerprint, count
    )
    external_healthy, local_reranker, checks["reranker"] = _reranker_check(settings)
    provider = settings.generation_api_key is not None
    checks["generation"] = HealthCheck(
        status="ok" if provider else "degraded",
        detail="provider" if provider else "extractive",
        model_id=settings.generation_model if provider else None,
    )
    probe = CapabilityProbe(
        embedding_healthy=embedding_healthy,
        index_compatible=hybrid_ready,
        external_reranker_configured=settings.reranker_base_url is not None,
        external_reranker_healthy=external_healthy,
        local_reranker_available=local_reranker,
        provider_generation_configured=provider,
        embedding_identity=EmbeddingModelIdentity(
            model_id=EMBEDDING_MODEL_ID,
            model_revision=EMBEDDING_MODEL_REVISION,
            dimension=EMBEDDING_DIMENSION,
            normalize_embeddings=True,
        ),
        reranker_identity=RerankerModelIdentity(
            model_id=RERANKER_MODEL_ID,
            model_revision=RERANKER_MODEL_REVISION,
        ),
        generation_model=settings.generation_model,
    )
    try:
        plan = resolve_capability_plan(probe, mode=settings.app_mode)
    except CapabilityResolutionError as error:
        return HealthPayload(
            app_mode=settings.app_mode,
            model_id=MODEL_ID,
            ready=False,
            answer_ready=False,
            plan=None,
            degraded_stages=(),
            reasons=error.reasons,
            corpus_fingerprint=index.corpus_fingerprint,
            document_count=count,
            checks=checks,
        )
    return HealthPayload(
        app_mode=settings.app_mode,
        model_id=MODEL_ID,
        ready=True,
        answer_ready=sparse_ready,
        plan=plan,
        degraded_stages=tuple(plan.degraded),
        reasons=plan.reasons,
        corpus_fingerprint=index.corpus_fingerprint,
        document_count=count,
        checks=checks,
    )


def health_exit_code(payload: HealthPayload) -> int:
    """Zero only when the configured runtime can start."""
    return 0 if payload.ready else 1


def render_human(payload: HealthPayload) -> str:
    """Concise content-free human diagnostics."""
    plan = payload.plan
    plan_text = (
        f"{plan.retrieval}, {plan.reranking}, {plan.generation}"
        if plan is not None
        else "unresolved"
    )
    lines = [
        f"mode: {payload.app_mode}",
        f"model: {payload.model_id}",
        f"ready: {str(payload.ready).lower()}",
        f"answer_ready: {str(payload.answer_ready).lower()}",
        f"plan: {plan_text}",
    ]
    lines.extend(
        f"{name}: {check.status} ({check.detail})" for name, check in payload.checks.items()
    )
    if payload.reasons:
        lines.append("reasons: " + ", ".join(payload.reasons))
    return "\n".join(lines)


__all__ = [
    "HealthCheck",
    "HealthPayload",
    "build_health_payload",
    "health_exit_code",
    "parse_health_payload",
    "render_human",
]
