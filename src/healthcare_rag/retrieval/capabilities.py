"""Startup-resolved capability plan: the decoupled auto/reference vocabulary.

The runtime never switches retrieval/reranking/generation products inside a
request: the composition root resolves one immutable :class:`CapabilityPlan`
at startup and every request follows it. This module is the pure,
provider-neutral resolver behind that contract:

- :class:`CapabilityProbe` is the wiring layer's health/identity input
  (embedding health, index compatibility, reranker availability, provider
  generation configuration) — pure data, no adapters, no SDKs;
- :func:`resolve_capability_plan` maps a probe to a plan in one of two
  modes:
  - ``auto`` — fallback-capable: hybrid retrieval when the embedding
    service is healthy AND the index is compatible, otherwise Weaviate
    BM25; external reranker when healthy, otherwise the lightweight local
    FlashRank adapter, otherwise no learned reranking; provider generation
    when configured, otherwise extractive. Every fallback is recorded as a
    short machine-readable ``reason`` under the affected ``degraded``
    stage — never prose;
  - ``reference`` — the strict path: hybrid retrieval, a learned reranker,
    provider generation, and a matching index are all REQUIRED; any
    missing capability raises :class:`CapabilityResolutionError` at startup
    (fail closed, no fallback).

The plan exposes ``retrieval``/``embedding``/``reranking``/``generation``
backends, the optional pinned identities, and the parallel
``degraded``/``reasons`` tuples for diagnostics (``/healthz``, doctor).
Resolution is deterministic: the same probe and mode always yield the same
plan, so the startup decision is reproducible and reviewable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    RerankerModelIdentity,
)

CapabilityMode = Literal["auto", "reference"]
RetrievalBackend = Literal["weaviate-hybrid", "weaviate-bm25"]
EmbeddingBackend = Literal["enabled", "disabled"]
RerankBackend = Literal["external", "local", "none"]
GenerationBackend = Literal["provider", "extractive"]
CapabilityStage = Literal["retrieval", "embedding", "reranking", "generation"]

#: Machine-readable fallback reasons recorded alongside the degraded stage.
#: These are short stable tokens (never prose) so diagnostics can surface
#: them without inventing narrative.
REASON_EMBEDDING_UNHEALTHY = "embedding-unhealthy"
REASON_INDEX_INCOMPATIBLE = "index-incompatible"
REASON_RETRIEVAL_FALLBACK_BM25 = "retrieval-fallback-bm25"
REASON_EXTERNAL_RERANKER_UNHEALTHY = "external-reranker-unhealthy"
REASON_NO_RERANKER_AVAILABLE = "no-reranker-available"
REASON_PROVIDER_GENERATION_UNCONFIGURED = "provider-generation-unconfigured"


class CapabilityResolutionError(ValueError):
    """A reference capability plan cannot be satisfied; startup fails closed.

    Reference mode deliberately has no fallback: the composition root raises
    this error before any request runs, and the machine-readable
    :attr:`reasons` tuple names every missing requirement for diagnostics.
    """

    def __init__(self, *, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        super().__init__("reference capability plan rejected: " + "; ".join(reasons))


class CapabilityProbe(StrictModel):
    """Startup health/identity inputs resolved once by the wiring layer.

    Every field is a pure boolean or optional identity — the adapter probes
    (embedding health, gateway schema/count checks, reranker readiness,
    FlashRank availability, provider configuration) run in the composition
    root and their results are recorded here; this model never performs I/O.
    """

    embedding_healthy: bool
    index_compatible: bool
    external_reranker_configured: bool
    external_reranker_healthy: bool
    local_reranker_available: bool
    provider_generation_configured: bool
    embedding_identity: EmbeddingModelIdentity | None = None
    reranker_identity: RerankerModelIdentity | None = None
    generation_model: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _health_requires_configuration(self) -> CapabilityProbe:
        """Reject a healthy external reranker that is not configured."""
        if self.external_reranker_healthy and not self.external_reranker_configured:
            raise ValueError("external reranker cannot be healthy when it is not configured")
        return self


class CapabilityPlan(StrictModel):
    """The immutable startup capability plan every request follows.

    ``retrieval``/``embedding``/``reranking``/``generation`` name the exact
    backends the composition root must build; ``degraded`` lists the stages
    that fell back and ``reasons`` the parallel short reason tokens (both
    empty in a fully capable plan). Cross-field validation rejects an
    inconsistent plan (for example hybrid retrieval without an embedder) so
    a wiring mistake fails closed at construction.
    """

    schema_version: Literal[1] = 1
    mode: CapabilityMode
    retrieval: RetrievalBackend
    embedding: EmbeddingBackend
    reranking: RerankBackend
    generation: GenerationBackend
    embedding_identity: EmbeddingModelIdentity | None = None
    reranker_identity: RerankerModelIdentity | None = None
    generation_model: str | None = Field(default=None, min_length=1)
    degraded: tuple[CapabilityStage, ...] = ()
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent_plan(self) -> CapabilityPlan:
        """Enforce the plan invariants before any wiring consumes it."""
        if len(self.degraded) != len(set(self.degraded)):
            raise ValueError("degraded stages must not repeat")
        if len(self.reasons) != len(set(self.reasons)):
            raise ValueError("reasons must not repeat")
        if len(self.degraded) != len(self.reasons):
            raise ValueError("degraded stages and reasons must be parallel")
        if self.retrieval == "weaviate-hybrid" and self.embedding != "enabled":
            raise ValueError("weaviate-hybrid retrieval requires an enabled embedder")
        if self.retrieval == "weaviate-bm25" and self.embedding != "disabled":
            raise ValueError("weaviate-bm25 retrieval requires no embedder")
        return self


def _hybrid_available(probe: CapabilityProbe) -> bool:
    """Hybrid retrieval is possible exactly when embedding is healthy and the index matches."""
    return probe.embedding_healthy and probe.index_compatible


def _resolve_auto(probe: CapabilityProbe) -> CapabilityPlan:
    """Fallback-capable resolution: every stage degrades to its documented fallback."""
    degraded: list[CapabilityStage] = []
    reasons: list[str] = []

    if _hybrid_available(probe):
        retrieval: RetrievalBackend = "weaviate-hybrid"
        embedding: EmbeddingBackend = "enabled"
    else:
        retrieval = "weaviate-bm25"
        embedding = "disabled"
        if not probe.embedding_healthy:
            degraded.append("embedding")
            reasons.append(REASON_EMBEDDING_UNHEALTHY)
        if not probe.index_compatible:
            degraded.append("retrieval")
            reasons.append(REASON_INDEX_INCOMPATIBLE)
        if "retrieval" not in degraded:
            degraded.append("retrieval")
            reasons.append(REASON_RETRIEVAL_FALLBACK_BM25)

    if probe.external_reranker_configured and probe.external_reranker_healthy:
        reranking: RerankBackend = "external"
    elif probe.local_reranker_available:
        reranking = "local"
        if probe.external_reranker_configured:
            degraded.append("reranking")
            reasons.append(REASON_EXTERNAL_RERANKER_UNHEALTHY)
    else:
        reranking = "none"
        degraded.append("reranking")
        reasons.append(
            REASON_EXTERNAL_RERANKER_UNHEALTHY
            if probe.external_reranker_configured
            else REASON_NO_RERANKER_AVAILABLE
        )

    if probe.provider_generation_configured:
        generation: GenerationBackend = "provider"
    else:
        generation = "extractive"
        degraded.append("generation")
        reasons.append(REASON_PROVIDER_GENERATION_UNCONFIGURED)

    return CapabilityPlan(
        mode="auto",
        retrieval=retrieval,
        embedding=embedding,
        reranking=reranking,
        generation=generation,
        embedding_identity=probe.embedding_identity,
        reranker_identity=probe.reranker_identity,
        generation_model=probe.generation_model,
        degraded=tuple(degraded),
        reasons=tuple(reasons),
    )


def _resolve_reference(probe: CapabilityProbe) -> CapabilityPlan:
    """Strict resolution: every reference capability is required, no fallback."""
    missing: list[str] = []
    if not probe.embedding_healthy:
        missing.append(REASON_EMBEDDING_UNHEALTHY)
    if not probe.index_compatible:
        missing.append(REASON_INDEX_INCOMPATIBLE)
    if probe.external_reranker_configured and probe.external_reranker_healthy:
        reranking: RerankBackend = "external"
    elif probe.local_reranker_available:
        reranking = "local"
    else:
        reranking = "none"
        if probe.external_reranker_configured:
            missing.append(REASON_EXTERNAL_RERANKER_UNHEALTHY)
        else:
            missing.append(REASON_NO_RERANKER_AVAILABLE)
    if not probe.provider_generation_configured:
        missing.append(REASON_PROVIDER_GENERATION_UNCONFIGURED)
    if missing:
        raise CapabilityResolutionError(reasons=tuple(missing))
    return CapabilityPlan(
        mode="reference",
        retrieval="weaviate-hybrid",
        embedding="enabled",
        reranking=reranking,
        generation="provider",
        embedding_identity=probe.embedding_identity,
        reranker_identity=probe.reranker_identity,
        generation_model=probe.generation_model,
    )


def resolve_capability_plan(probe: CapabilityProbe, *, mode: CapabilityMode) -> CapabilityPlan:
    """Resolve the startup capability plan for one probe in one mode.

    ``auto`` degrades each stage to its documented fallback and records the
    degraded stage plus a short reason; ``reference`` requires hybrid
    retrieval, a learned reranker, provider generation, and a matching index
    and raises :class:`CapabilityResolutionError` when any is missing. The
    result is deterministic and immutable; requests never switch modes.
    """
    if mode == "reference":
        return _resolve_reference(probe)
    return _resolve_auto(probe)


__all__ = [
    "REASON_EMBEDDING_UNHEALTHY",
    "REASON_EXTERNAL_RERANKER_UNHEALTHY",
    "REASON_INDEX_INCOMPATIBLE",
    "REASON_NO_RERANKER_AVAILABLE",
    "REASON_PROVIDER_GENERATION_UNCONFIGURED",
    "REASON_RETRIEVAL_FALLBACK_BM25",
    "CapabilityMode",
    "CapabilityPlan",
    "CapabilityProbe",
    "CapabilityResolutionError",
    "CapabilityStage",
    "EmbeddingBackend",
    "GenerationBackend",
    "RerankBackend",
    "RetrievalBackend",
    "resolve_capability_plan",
]
