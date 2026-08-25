"""Single configuration owner: environment settings, budgets, capability plan."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity, RerankerModelIdentity
from healthcare_rag.retrieval.embedding import EMBEDDING_MODEL_ID
from healthcare_rag.retrieval.indexing import (
    COLLECTION_NAME,
    WeaviateIndexConfig,
    WeaviateIndexManifest,
    load_index_manifest,
)
from healthcare_rag.retrieval.ranking import DEFAULT_FLASHRANK_MODEL
from healthcare_rag.retrieval.retry import RetryBudget


def _corpus_root() -> Path:
    """The single runtime corpus root (package data or checkout data)."""
    packaged = resources.files("healthcare_rag").joinpath("data")
    if packaged.is_dir():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[1] / "data"
    if checkout.is_dir():
        return checkout
    raise FileNotFoundError("runtime corpus resource not found")


DEFAULT_POLICY_BUDGET_SECONDS = 3.0
DEFAULT_RETRIEVAL_BUDGET_SECONDS = 15.0
DEFAULT_GENERATION_BUDGET_SECONDS = 30.0
DEFAULT_REQUEST_BUDGET_SECONDS = 45.0


class DegradationConfig(StrictModel):
    """Stage budgets bounded by one total request deadline."""

    policy_budget_seconds: float = Field(default=DEFAULT_POLICY_BUDGET_SECONDS, gt=0, le=600)
    retrieval_budget_seconds: float = Field(default=DEFAULT_RETRIEVAL_BUDGET_SECONDS, gt=0, le=600)
    generation_budget_seconds: float = Field(
        default=DEFAULT_GENERATION_BUDGET_SECONDS, gt=0, le=600
    )
    request_budget_seconds: float = Field(default=DEFAULT_REQUEST_BUDGET_SECONDS, gt=0, le=600)
    retry: RetryBudget = Field(default_factory=RetryBudget)

    @field_validator(
        "policy_budget_seconds",
        "retrieval_budget_seconds",
        "generation_budget_seconds",
        "request_budget_seconds",
    )
    @classmethod
    def _finite_budget(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("budgets must be finite")
        return value

    @model_validator(mode="after")
    def _stage_budgets_fit_request(self) -> DegradationConfig:
        stages = (
            self.policy_budget_seconds,
            self.retrieval_budget_seconds,
            self.generation_budget_seconds,
        )
        if any(stage > self.request_budget_seconds for stage in stages):
            raise ValueError("stage budgets must not exceed request_budget_seconds")
        return self


def load_degradation_config() -> DegradationConfig:
    """Load the degradation config for one settings instance."""
    return DegradationConfig()


CapabilityMode = Literal["auto", "reference"]
RetrievalBackend = Literal["weaviate-hybrid", "weaviate-bm25"]
EmbeddingBackend = Literal["enabled", "disabled"]
RerankBackend = Literal["external", "local", "none"]
GenerationBackend = Literal["provider", "extractive"]
CapabilityStage = Literal["retrieval", "embedding", "reranking", "generation"]

#: Machine-readable fallback reasons recorded alongside the degraded stage:
#: short stable tokens (never prose) so diagnostics surface them without
#: inventing narrative.
REASON_EMBEDDING_UNHEALTHY = "embedding-unhealthy"
REASON_INDEX_INCOMPATIBLE = "index-incompatible"
REASON_RETRIEVAL_FALLBACK_BM25 = "retrieval-fallback-bm25"
REASON_EXTERNAL_RERANKER_UNHEALTHY = "external-reranker-unhealthy"
REASON_NO_RERANKER_AVAILABLE = "no-reranker-available"
REASON_PROVIDER_GENERATION_UNCONFIGURED = "provider-generation-unconfigured"


class CapabilityResolutionError(ValueError):
    """A reference capability plan cannot be satisfied; startup fails closed."""

    def __init__(self, *, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        super().__init__("reference capability plan rejected: " + "; ".join(reasons))


@dataclass(frozen=True)
class CapabilityProbe:
    """Startup health/identity inputs resolved once by the wiring layer."""

    embedding_healthy: bool
    index_compatible: bool
    external_reranker_configured: bool
    external_reranker_healthy: bool
    local_reranker_available: bool
    provider_generation_configured: bool
    embedding_identity: EmbeddingModelIdentity | None = None
    reranker_identity: RerankerModelIdentity | None = None
    generation_model: str | None = None

    def __post_init__(self) -> None:
        # Reject a healthy external reranker that is not configured.
        if self.external_reranker_healthy and not self.external_reranker_configured:
            raise ValueError("external reranker cannot be healthy when it is not configured")


@dataclass(frozen=True)
class CapabilityPlan:
    """The immutable startup capability plan every request follows."""

    mode: CapabilityMode
    retrieval: RetrievalBackend
    embedding: EmbeddingBackend
    reranking: RerankBackend
    generation: GenerationBackend
    embedding_identity: EmbeddingModelIdentity | None = None
    reranker_identity: RerankerModelIdentity | None = None
    generation_model: str | None = None
    degraded: tuple[CapabilityStage, ...] = ()
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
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

    def to_dict(self) -> dict[str, object]:
        """JSON-safe public serialization (tuples become lists)."""
        return {
            "mode": self.mode,
            "retrieval": self.retrieval,
            "embedding": self.embedding,
            "reranking": self.reranking,
            "generation": self.generation,
            "embedding_identity": (
                self.embedding_identity.model_dump(mode="json")
                if self.embedding_identity is not None
                else None
            ),
            "reranker_identity": (
                self.reranker_identity.model_dump(mode="json")
                if self.reranker_identity is not None
                else None
            ),
            "generation_model": self.generation_model,
            "degraded": list(self.degraded),
            "reasons": list(self.reasons),
        }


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
    """Resolve the explicit/auto/reference capability plan from a probe."""
    if mode == "reference":
        return _resolve_reference(probe)
    return _resolve_auto(probe)


class Settings(BaseSettings):
    """Deferred, environment-backed runtime settings with validated paths."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Startup capability mode: exactly "auto" (default) or "reference".
    app_mode: CapabilityMode = "auto"

    # Generic OpenAI-compatible provider generation (selected by the plan
    # when GENERATION_API_KEY is set; the bounded SDK timeout must sit below
    # the generation stage budget).
    generation_api_key: SecretStr | None = None
    generation_base_url: str | None = "https://api.deepseek.com/v1"
    generation_model: str = "deepseek-v4-flash"
    generation_timeout_seconds: float = Field(default=20.0, gt=0)

    # Weaviate retrieval endpoints (compose stack overrides these).
    weaviate_http_url: str = "http://127.0.0.1:8080"
    weaviate_grpc_url: str = "127.0.0.1:50051"
    # Optional TEI embedding endpoint. Blank/absent env means NOT configured:
    # the runtime then skips probing and degrades to Weaviate BM25 in auto
    # mode (reference rejects startup), per the compose .env.example contract.
    embedding_base_url: str | None = None
    embedding_reported_model_id: str = EMBEDDING_MODEL_ID
    weaviate_collection: str = COLLECTION_NAME
    weaviate_timeout_seconds: float = Field(default=8.0, gt=0)
    weaviate_max_retries: int = Field(default=3, ge=0, le=10)
    # The pinned deterministic index artifact (``index build``); when set, the
    # runtime verifies it and fails closed when missing or stale.
    weaviate_index_manifest: Path | None = None

    # Retrieval tuning shared by the hybrid and BM25 Weaviate retrievers.
    retrieval_limit: int = 4
    hybrid_alpha: float = Field(default=0.5, ge=0, le=1)
    bm25f_properties: tuple[str, ...] = ("contextualized", "heading_path")
    hybrid_vector_threshold: float = Field(default=0.0, ge=0, le=1)
    hybrid_candidate_depth: int = Field(default=20, gt=0)
    hybrid_rrf_k: int = Field(default=60, gt=0)
    hybrid_variant_weight: float = Field(default=0.25, gt=0, le=1.0)

    # Learned reranking: external generic HTTP client or local FlashRank.
    # Blank/absent env means NOT configured (auto falls back to FlashRank).
    reranker_base_url: str | None = None
    # Bounded client timeout; must sit below the retrieval stage budget.
    reranker_timeout_seconds: float = Field(default=14.0, gt=0)
    rerank_depth: int = Field(default=10, gt=0)
    rerank_blend_weight: float = Field(default=0.2, ge=0, le=1)
    flashrank_model: str = DEFAULT_FLASHRANK_MODEL
    flashrank_cache_dir: str | None = None

    # Corpus resources: data_dir is the corpus root, docs_dir its monographs.
    data_dir: Path = Field(default_factory=lambda: _corpus_root())
    docs_dir: Path = Field(default_factory=lambda: _corpus_root() / "monographs")

    @field_validator(
        "hybrid_variant_weight",
        "rerank_blend_weight",
        "reranker_timeout_seconds",
        "generation_timeout_seconds",
    )
    @classmethod
    def _finite_values(cls, value: float) -> float:
        """Reject non-finite weights and timeouts before any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("weights and timeouts must be finite")
        return value

    @field_validator("embedding_base_url", "reranker_base_url", "generation_api_key", mode="before")
    @classmethod
    def _blank_value_is_unset(cls, value: object) -> object:
        """Treat blank optional endpoint and credential values as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _bounded_depths(self) -> Settings:
        if not self.retrieval_limit <= self.rerank_depth <= self.hybrid_candidate_depth:
            raise ValueError("require retrieval_limit <= rerank_depth <= hybrid_candidate_depth")
        return self

    def build_weaviate_index_config(self) -> WeaviateIndexConfig:
        """Map the flat endpoint settings onto the adapter's index config."""
        return WeaviateIndexConfig(
            weaviate_http_url=self.weaviate_http_url,
            weaviate_grpc_url=self.weaviate_grpc_url,
            embedding_base_url=self.embedding_base_url,
            embedding_reported_model_id=self.embedding_reported_model_id,
            timeout_seconds=self.weaviate_timeout_seconds,
            max_retries=self.weaviate_max_retries,
            collection=self.weaviate_collection,
        )

    def weaviate_manifest(self) -> WeaviateIndexManifest | None:
        """Load the pinned index manifest (strictly validated), or None."""
        if self.weaviate_index_manifest is None:
            return None
        return load_index_manifest(self.weaviate_index_manifest)


#: Machine-readable reason token for a violated timeout ladder (doctor/healthz/models surface it).
REASON_TIMEOUT_LADDER_VIOLATION = "timeout-ladder-violation"


class TimeoutLadderError(ValueError):
    """A stage SDK timeout or stage budget violates the strict timeout ladder."""


def validate_timeout_ladder(settings: Settings, degradation: DegradationConfig) -> None:
    """SDK timeout < stage budget < request total; shared authority for runtime and diagnostics."""
    if not (
        settings.reranker_timeout_seconds
        < degradation.retrieval_budget_seconds
        < degradation.request_budget_seconds
    ):
        raise TimeoutLadderError(
            "timeout ladder violation: RERANKER_TIMEOUT_SECONDS must be below the "
            "retrieval stage budget, which must be below the request total"
        )
    if not (
        settings.generation_timeout_seconds
        < degradation.generation_budget_seconds
        < degradation.request_budget_seconds
    ):
        raise TimeoutLadderError(
            "timeout ladder violation: GENERATION_TIMEOUT_SECONDS must be below the "
            "generation stage budget, which must be below the request total"
        )
