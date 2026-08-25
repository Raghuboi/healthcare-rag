"""Content-free diagnostics for the startup-resolved runtime plan."""

from __future__ import annotations

import asyncio
from typing import Literal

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
from healthcare_rag.retrieval.indexing import (
    ManifestMismatchError,
    load_corpus,
)
from healthcare_rag.retrieval.ranking import (
    RERANKER_MODEL_ID,
)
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
    reasons: tuple[str, ...]
    corpus_fingerprint: str | None
    document_count: int | None
    checks: dict[str, HealthCheck]


def _checks(
    settings: Settings,
    probe: CapabilityProbe,
    *,
    sparse_ready: bool,
    object_count: int | None,
    selected_plan: CapabilityPlan | None,
) -> dict[str, HealthCheck]:
    """Render current dependency state without resolving another plan."""
    if settings.embedding_base_url is None:
        embedding = HealthCheck(status="unavailable", detail="not-configured")
    elif probe.embedding_healthy:
        embedding = HealthCheck(
            status="ok", detail="pinned-model", model_id=settings.embedding_reported_model_id
        )
    else:
        embedding = HealthCheck(status="unavailable", detail="endpoint-or-identity-mismatch")

    if probe.index_compatible:
        index = HealthCheck(status="ok", detail="hybrid-manifest", object_count=object_count)
    elif sparse_ready:
        index = HealthCheck(status="degraded", detail="bm25-ready", object_count=object_count)
    else:
        index = HealthCheck(status="unavailable", detail="collection-unavailable")

    if selected_plan is not None and selected_plan.reranking == "external":
        reranker = HealthCheck(
            status="ok" if probe.external_reranker_healthy else "unavailable",
            detail=(
                "selected-external"
                if probe.external_reranker_healthy
                else "selected-external-unavailable"
            ),
            model_id=RERANKER_MODEL_ID,
        )
    elif selected_plan is not None and selected_plan.reranking == "local":
        reranker = HealthCheck(
            status="ok" if probe.local_reranker_available else "unavailable",
            detail=(
                "selected-local" if probe.local_reranker_available else "selected-local-unavailable"
            ),
        )
    elif probe.external_reranker_healthy:
        reranker = HealthCheck(status="ok", detail="external", model_id=RERANKER_MODEL_ID)
    elif probe.local_reranker_available:
        reranker = HealthCheck(
            status="degraded" if probe.external_reranker_configured else "ok",
            detail="local-flashrank",
        )
    else:
        reranker = HealthCheck(status="unavailable", detail="no-learned-reranker")

    provider = probe.provider_generation_configured
    generation = HealthCheck(
        status="ok" if provider else "degraded",
        detail="provider" if provider else "extractive",
        model_id=settings.generation_model if provider else None,
    )
    return {
        "embedding": embedding,
        "index": index,
        "reranker": reranker,
        "generation": generation,
    }


def _selected_plan_ready(
    plan: CapabilityPlan, probe: CapabilityProbe, *, sparse_ready: bool
) -> bool:
    """Whether the already selected plan can currently answer factual requests."""
    retrieval_ready = sparse_ready and (
        plan.retrieval == "weaviate-bm25" or (probe.embedding_healthy and probe.index_compatible)
    )
    reranker_ready = (
        plan.reranking == "none"
        or (plan.reranking == "external" and probe.external_reranker_healthy)
        or (plan.reranking == "local" and probe.local_reranker_available)
    )
    generation_ready = plan.generation == "extractive" or probe.provider_generation_configured
    return retrieval_ready and reranker_ready and generation_ready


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
        reasons=reasons,
        corpus_fingerprint=None,
        document_count=None,
        checks=checks,
    )


async def build_health_payload_async(
    settings: Settings, *, selected_plan: CapabilityPlan | None = None
) -> HealthPayload:
    """Probe current health and report either a doctor or immutable runtime plan."""
    checks: dict[str, HealthCheck] = {}
    try:
        validate_timeout_ladder(settings, load_degradation_config())
    except TimeoutLadderError:
        checks["config"] = HealthCheck(status="unavailable", detail="timeout-ladder-violation")
        return _unready_payload(settings, reasons=(REASON_TIMEOUT_LADDER_VIOLATION,), checks=checks)
    try:
        corpus_manifest, records = await asyncio.to_thread(
            load_corpus, settings.data_dir, settings.docs_dir
        )
    except ManifestMismatchError:
        checks["corpus"] = HealthCheck(status="unavailable", detail="corpus-invalid")
        return _unready_payload(settings, reasons=("corpus-invalid",), checks=checks)
    count = len(records)
    checks["corpus"] = HealthCheck(status="ok", detail="validated", object_count=count)
    # Import lazily so the composition root can expose health without a module cycle.
    from healthcare_rag.app import probe_capabilities

    current = await probe_capabilities(
        settings,
        corpus_manifest.corpus_fingerprint,
        count,
        generation_key=settings.generation_api_key,
    )
    try:
        probe = current.capabilities
        sparse_ready = current.gateway is not None
        checks.update(
            _checks(
                settings,
                probe,
                sparse_ready=sparse_ready,
                object_count=current.expected_object_count,
                selected_plan=selected_plan,
            )
        )
        if selected_plan is None:
            try:
                plan = resolve_capability_plan(probe, mode=settings.app_mode)
            except CapabilityResolutionError as error:
                return HealthPayload(
                    app_mode=settings.app_mode,
                    model_id=MODEL_ID,
                    ready=False,
                    answer_ready=False,
                    plan=None,
                    reasons=error.reasons,
                    corpus_fingerprint=corpus_manifest.corpus_fingerprint,
                    document_count=count,
                    checks=checks,
                )
            ready = True
            answer_ready = sparse_ready
        else:
            plan = selected_plan
            ready = _selected_plan_ready(plan, probe, sparse_ready=sparse_ready)
            answer_ready = ready
        return HealthPayload(
            app_mode=settings.app_mode,
            model_id=MODEL_ID,
            ready=ready,
            answer_ready=answer_ready,
            plan=plan,
            reasons=plan.reasons,
            corpus_fingerprint=corpus_manifest.corpus_fingerprint,
            document_count=count,
            checks=checks,
        )
    finally:
        if current.gateway is not None:
            await asyncio.to_thread(current.gateway.close)


def build_health_payload(settings: Settings) -> HealthPayload:
    """Build one-shot doctor diagnostics using the shared startup probe."""
    return asyncio.run(build_health_payload_async(settings))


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
    "build_health_payload_async",
    "health_exit_code",
    "render_human",
]
