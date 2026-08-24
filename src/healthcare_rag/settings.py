"""Validated runtime configuration and resource path resolution.

Constructing :class:`Settings` performs no I/O and creates no clients. The
flat knobs below feed the startup capability probe and the immutable
auto/reference plan (:mod:`healthcare_rag.retrieval.capabilities`): ``auto``
(default) degrades per stage (Weaviate hybrid -> Weaviate BM25; external
generic HTTP reranker -> local FlashRank -> none; provider generation ->
extractive); ``reference`` requires the full semantic plan and fails closed
with :class:`CapabilityResolutionError` before serving. The deterministic
safety policy is the only policy; requests never switch modes or backends.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from healthcare_rag.adapters.retrieval.flashrank import DEFAULT_FLASHRANK_MODEL
from healthcare_rag.ingestion.weaviate_index import (
    COLLECTION_NAME,
    EMBEDDING_MODEL_ID,
    WeaviateIndexConfig,
    WeaviateIndexManifest,
    load_index_manifest,
)
from healthcare_rag.retrieval.capabilities import CapabilityMode


def _corpus_root() -> Path:
    """The single runtime corpus root (package data or checkout data)."""
    packaged = resources.files("healthcare_rag").joinpath("data")
    if packaged.is_dir():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "data"
    if checkout.is_dir():
        return checkout
    raise FileNotFoundError("runtime corpus resource not found")


def default_eval_dataset() -> Path:
    """The reviewed eval dataset (package data or checkout evals/cases.yaml)."""
    packaged = resources.files("healthcare_rag").joinpath("data", "evals", "cases.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed eval dataset not found")


def default_holdout_dataset() -> Path:
    """The reviewed retrieval holdout dataset (package or checkout)."""
    packaged = resources.files("healthcare_rag").joinpath("data", "evals", "cases-holdout.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases-holdout.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed retrieval holdout dataset not found")


class Settings(BaseSettings):
    """Deferred, environment-backed runtime settings with validated paths."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Startup capability mode: exactly "auto" (default) or "reference".
    app_mode: CapabilityMode = "auto"

    # Generic OpenAI-compatible provider generation (selected by the plan
    # when GENERATION_API_KEY is set; the bounded SDK timeout must sit below
    # the generation stage budget).
    generation_api_key: str | None = None
    generation_base_url: str | None = None
    generation_model: str = "gpt-4o-mini"
    generation_timeout_seconds: float = Field(default=8.0, gt=0)

    # Weaviate retrieval endpoints (compose stack overrides these).
    weaviate_http_url: str = "http://127.0.0.1:8080"
    weaviate_grpc_url: str = "127.0.0.1:50051"
    # Optional TEI embedding endpoint. Blank/absent env means NOT configured:
    # the runtime then skips probing and degrades to Weaviate BM25 in auto
    # mode (reference rejects startup), per the compose .env.example contract.
    embedding_base_url: str | None = "http://127.0.0.1:8001"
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
    reranker_timeout_seconds: float = Field(default=5.0, gt=0)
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

    @field_validator("embedding_base_url", "reranker_base_url", mode="before")
    @classmethod
    def _blank_endpoint_is_unset(cls, value: object) -> object:
        """Treat blank endpoint env values as unset.

        The compose .env.example ships blank EMBEDDING_BASE_URL and
        RERANKER_BASE_URL so auto mode never probes services the reviewer
        did not select; an empty string must not become a malformed URL.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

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
