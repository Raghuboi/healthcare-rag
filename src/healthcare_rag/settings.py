"""Validated runtime configuration and resource path resolution.

Resource resolution and settings live here so no provider client, corpus, or
network I/O happens at import time: constructing :class:`Settings` only
resolves filesystem paths lazily via defaults, and no client is ever created
until :class:`healthcare_rag.bootstrap.ApplicationRuntime` starts.

The retrieval profile seam: :class:`Settings` selects one named profile from
the retrieval vocabulary (:data:`healthcare_rag.retrieval.profiles.PROFILE_IDS`).
``lexical-baseline-v1`` maps to the accepted planned-BM25 runtime and is the
default, so behavior is unchanged. Any other profile is a configuration
contract only: selecting one fails closed at construction because no adapter
implements it yet. The strict, discriminated configuration types below
(safety, generator/model, and the retrieval profiles) validate incompatible
combinations before any I/O, and :meth:`Settings.build_retrieval_profile`,
:meth:`Settings.build_generator_config`, and :meth:`Settings.build_safety_config`
are the only ways the composition root reads them.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.profiles import (
    LexicalBaselineProfileV1,
    ProfileId,
    RetrievalProfile,
)
from healthcare_rag.safety.intents import SemanticIntent
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
    SemanticRouteBankConfig,
)


def _corpus_root() -> Path:
    """Resolve the single runtime corpus root from package or checkout.

    Non-editable installs carry the corpus under ``healthcare_rag/corpus``
    (see the wheel ``force-include`` map in ``pyproject.toml``); editable and
    source checkouts read the repository-root ``corpus`` directory.  Every
    runtime corpus resource (manifest, chunks, sources) resolves from this
    one root: no separate data/docs lookup exists anymore.
    """
    packaged = resources.files("healthcare_rag").joinpath("corpus")
    if packaged.is_dir():
        # For regular filesystem packages (editable and wheel installs) the
        # traversable is a real pathlib.Path; str() recovers the filesystem path.
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "corpus"
    if checkout.is_dir():
        return checkout
    raise FileNotFoundError("runtime corpus resource not found")


def default_eval_dataset() -> Path:
    """Resolve the reviewed eval dataset from the installed package or checkout."""
    packaged = resources.files("healthcare_rag").joinpath("corpus", "evals", "cases.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed eval dataset not found")


def default_holdout_dataset() -> Path:
    """Resolve the reviewed independent retrieval holdout dataset."""
    packaged = resources.files("healthcare_rag").joinpath("corpus", "evals", "cases-holdout.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases-holdout.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed retrieval holdout dataset not found")


class DeterministicSafetyConfig(StrictModel):
    """Safety configuration with no semantic stage: the current runtime."""

    mode: Literal["deterministic"] = "deterministic"


class SemanticEnhancedSafetyConfig(StrictModel):
    """Safety configuration with a pinned, non-blocking semantic classifier.

    The classifier is pinned to an immutable model revision and a bounded
    confidence floor; the classifier itself is never the blocking authority
    (see ``safety/semantic.py``). ``route_bank`` carries the reviewed
    centroid/exemplar configuration (per-class thresholds, winner margin,
    route version) and ``embedding_service_url`` points the adapter's HTTP
    embedder at the pinned encoder; both are configuration contracts only —
    the composite policy is built by the ``adapters/safety`` factory, never
    by the deterministic policy.
    """

    mode: Literal["semantic-enhanced"] = "semantic-enhanced"
    classifier: SemanticClassifierModel
    # Reviewed calibration: class thresholds sit at 0.30-0.35; the floor must
    # sit above them but below the confident band. Dev low-confidence rate is
    # 0.0 at this floor; the blind holdout's lowest confident non-risk verdict
    # is 0.56.
    confidence_floor: float = Field(default=0.55, ge=0, le=1)
    route_bank: SemanticRouteBankConfig
    embedding_service_url: str | None = None

    @field_validator("confidence_floor")
    @classmethod
    def _finite_confidence_floor(cls, value: float) -> float:
        """Reject non-finite confidence floors before they reach the policy."""
        if not math.isfinite(value):
            raise ValueError("confidence_floor must be finite")
        return value


SafetyConfiguration = Annotated[
    DeterministicSafetyConfig | SemanticEnhancedSafetyConfig,
    Field(discriminator="mode"),
]


class ExtractiveGeneratorConfig(StrictModel):
    """Generation model configuration for the deterministic extractive runtime."""

    kind: Literal["extractive"] = "extractive"


class OpenAIGeneratorConfig(StrictModel):
    """Generation model configuration for the optional OpenAI provider."""

    kind: Literal["openai"] = "openai"
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)


GeneratorConfiguration = Annotated[
    ExtractiveGeneratorConfig | OpenAIGeneratorConfig,
    Field(discriminator="kind"),
]


class Settings(BaseSettings):
    """Deferred, environment-backed runtime settings with validated resource paths."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    generator: str = "extractive"
    # One corpus root: data_dir is the corpus root (manifest.json + chunks/)
    # and docs_dir is its sources/ subdirectory. Both derive from _corpus_root,
    # so checkout, wheel, and container resolve identical resources; the
    # names are kept for the retrieval/eval consumers that read them.
    data_dir: Path = Field(default_factory=lambda: _corpus_root())
    docs_dir: Path = Field(default_factory=lambda: _corpus_root() / "sources")
    retrieval_limit: int = 4
    query_planning: Literal["none", "section", "full"] = "full"
    query_planning_candidate_depth: int = Field(default=20, gt=0)
    query_planning_variant_weight: float = Field(default=0.25, gt=0, le=1.0)
    query_planning_rrf_k: int = Field(default=60, gt=0)
    retrieval_profile: ProfileId = "lexical-baseline-v1"
    semantic_safety_enabled: bool = False
    semantic_classifier_model: str | None = None
    semantic_classifier_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")
    semantic_confidence_floor: float = Field(default=0.55, ge=0, le=1)
    semantic_route_version: str = "route-bank-v1"
    semantic_strategy: Literal["centroid", "exemplar"] = "centroid"
    semantic_winner_margin: float = Field(default=0.05, ge=0, le=1)
    semantic_class_thresholds: dict[str, float] | None = None
    embedding_service_url: str | None = None

    @field_validator("query_planning_variant_weight", "semantic_confidence_floor")
    @classmethod
    def _finite_weights(cls, value: float) -> float:
        """Reject non-finite weights before they reach fusion or policy arithmetic."""
        if not math.isfinite(value):
            raise ValueError("weights must be finite")
        return value

    @field_validator("semantic_winner_margin")
    @classmethod
    def _finite_margin(cls, value: float) -> float:
        """Reject non-finite margins before they reach the adjudicator band."""
        if not math.isfinite(value):
            raise ValueError("semantic_winner_margin must be finite")
        return value

    @field_validator("semantic_class_thresholds")
    @classmethod
    def _finite_bounded_thresholds(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        """Reject non-finite or out-of-range per-class thresholds."""
        if value is None:
            return None
        for intent, threshold in value.items():
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"threshold for {intent!r} must be finite and in [0, 1]")
        return value

    @model_validator(mode="after")
    def _validate_profile_combinations(self) -> Settings:
        """Reject incompatible profile combinations before any I/O happens.

        Only the accepted baseline profile has an adapter today; every other
        profile in the retrieval vocabulary is a configuration contract with
        no implementation, so selecting one is a configuration error.
        Semantic safety requires a pinned classifier model and immutable
        revision; enabling it without them is a configuration error.
        """
        if self.retrieval_profile != "lexical-baseline-v1":
            raise ValueError(
                f"retrieval profile {self.retrieval_profile!r} is not implemented: "
                "no adapter exists yet; keep retrieval_profile='lexical-baseline-v1'"
            )
        if self.semantic_safety_enabled and (
            self.semantic_classifier_model is None or self.semantic_classifier_revision is None
        ):
            raise ValueError(
                "SEMANTIC_SAFETY_ENABLED requires SEMANTIC_CLASSIFIER_MODEL and "
                "SEMANTIC_CLASSIFIER_REVISION (pinned immutable revision)"
            )
        return self

    def build_retrieval_profile(self) -> RetrievalProfile:
        """Build the selected retrieval profile from the flat tuning settings.

        ``lexical-baseline-v1`` maps every material tuning setting onto the
        accepted planned-BM25 profile; the planner fingerprint is included so
        the profile identity covers the reviewed planner tables. Any other
        profile is rejected here too (defense in depth; the constructor
        already rejects it).
        """
        if self.retrieval_profile != "lexical-baseline-v1":
            raise ValueError(
                f"retrieval profile {self.retrieval_profile!r} is not implemented: "
                "no adapter exists yet"
            )
        return LexicalBaselineProfileV1(
            retrieval_limit=self.retrieval_limit,
            query_planning_mode=self.query_planning,
            query_planning_candidate_depth=self.query_planning_candidate_depth,
            query_planning_variant_weight=self.query_planning_variant_weight,
            query_planning_rrf_k=self.query_planning_rrf_k,
        )

    def build_generator_config(self) -> GeneratorConfiguration:
        """Build the discriminated generator/model configuration.

        An unknown generator value and the optional OpenAI provider without a
        key are configuration errors raised here, before any provider client
        is created.
        """
        if self.generator == "extractive":
            return ExtractiveGeneratorConfig()
        if self.generator == "openai":
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required when GENERATOR=openai")
            return OpenAIGeneratorConfig(api_key=self.openai_api_key, model=self.openai_model)
        raise ValueError("GENERATOR must be 'extractive' or 'openai'")

    def build_safety_config(self) -> SafetyConfiguration:
        """Build the discriminated safety configuration.

        Deterministic-only is the current runtime; the semantic-enhanced
        variant requires the pinned classifier the constructor already
        validated, plus the reviewed route-bank options (per-class
        thresholds, winner margin, route version). This method is the only
        way the composition root reads the safety mode.
        """
        model = self.semantic_classifier_model
        revision = self.semantic_classifier_revision
        if not self.semantic_safety_enabled:
            return DeterministicSafetyConfig()
        if model is None or revision is None:
            raise ValueError(
                "SEMANTIC_SAFETY_ENABLED requires SEMANTIC_CLASSIFIER_MODEL and "
                "SEMANTIC_CLASSIFIER_REVISION (pinned immutable revision)"
            )
        thresholds = {
            SemanticIntent(intent): threshold
            for intent, threshold in (self.semantic_class_thresholds or {}).items()
        }
        return SemanticEnhancedSafetyConfig(
            classifier=SemanticClassifierModel(model_id=model, model_revision=revision),
            confidence_floor=self.semantic_confidence_floor,
            route_bank=SemanticRouteBankConfig(
                route_version=self.semantic_route_version,
                strategy=self.semantic_strategy,
                class_thresholds=thresholds,
                winner_margin=self.semantic_winner_margin,
            ),
            embedding_service_url=self.embedding_service_url,
        )
