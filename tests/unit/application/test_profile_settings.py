"""Discriminated settings contracts: profiles, safety, and generator configs."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.profiles import (
    LexicalBaselineProfileV1,
    WeaviateHybridRerankedProfileV1,
)
from healthcare_rag.safety.intents import SemanticIntent
from healthcare_rag.safety.semantic import SemanticClassifierModel
from healthcare_rag.settings import (
    DeterministicSafetyConfig,
    ExtractiveGeneratorConfig,
    OpenAIGeneratorConfig,
    SemanticEnhancedSafetyConfig,
    Settings,
)

_REVISION = "a" * 40


def test_default_settings_select_the_semantic_profile() -> None:
    settings = Settings()
    assert settings.retrieval_profile == "weaviate-hybrid-reranked-v1"
    assert settings.semantic_safety_enabled is True
    assert settings.semantic_confidence_floor == 0.55


def test_weaviate_profile_selection_builds_the_primary_profile() -> None:
    settings = Settings(retrieval_profile="weaviate-hybrid-reranked-v1")
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    assert profile.kind == "weaviate-hybrid-reranked-v1"
    assert profile.embedding.model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert profile.embedding.dimension == 1024
    assert profile.hybrid_alpha == settings.hybrid_alpha
    assert profile.candidate_depth == settings.hybrid_candidate_depth
    assert profile.rrf_k == settings.hybrid_rrf_k
    assert profile.rewritten_query_weight == settings.hybrid_variant_weight
    assert profile.original_query_weight == 1.0
    assert profile.final_depth == profile.rerank_depth == settings.retrieval_limit
    assert profile.bm25f_properties == ("contextualized", "heading_path")
    assert profile.vector_threshold == 0.0


def test_weaviate_profile_settings_map_every_tuning_field() -> None:
    settings = Settings(
        retrieval_profile="weaviate-hybrid-reranked-v1",
        hybrid_alpha=0.7,
        hybrid_candidate_depth=30,
        hybrid_rrf_k=90,
        hybrid_variant_weight=0.5,
        hybrid_vector_threshold=0.02,
        bm25f_properties=("contextualized",),
        retrieval_limit=6,
    )
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    assert profile.hybrid_alpha == 0.7
    assert profile.candidate_depth == 30
    assert profile.rrf_k == 90
    assert profile.rewritten_query_weight == 0.5
    assert profile.vector_threshold == 0.02
    assert profile.bm25f_properties == ("contextualized",)
    assert profile.retrieval_limit == 6
    assert profile.final_depth == 6


def test_weaviate_profile_fingerprint_covers_the_tuning_fields() -> None:
    base = Settings(retrieval_profile="weaviate-hybrid-reranked-v1").build_retrieval_profile()
    assert isinstance(base, WeaviateHybridRerankedProfileV1)
    changed = Settings(
        retrieval_profile="weaviate-hybrid-reranked-v1", hybrid_alpha=0.6
    ).build_retrieval_profile()
    assert isinstance(changed, WeaviateHybridRerankedProfileV1)
    assert changed.fingerprint != base.fingerprint


def test_build_weaviate_index_config_maps_the_endpoint_settings() -> None:
    settings = Settings(
        weaviate_http_url="http://weaviate:8080",
        weaviate_grpc_url="weaviate:50051",
        embedding_base_url="http://embedding-service:80",
        weaviate_collection="MonographEvidence",
        weaviate_timeout_seconds=30.0,
        weaviate_max_retries=5,
    )
    config = settings.build_weaviate_index_config()
    assert config.weaviate_http_url == "http://weaviate:8080"
    assert config.weaviate_grpc_url == "weaviate:50051"
    assert config.embedding_base_url == "http://embedding-service:80"
    assert config.collection == "MonographEvidence"
    assert config.timeout_seconds == 30.0
    assert config.max_retries == 5


def test_weaviate_manifest_fails_closed_when_configured_but_missing(tmp_path) -> None:
    missing = tmp_path / "manifest.json"
    settings = Settings(weaviate_index_manifest=missing)
    from healthcare_rag.ingestion.weaviate_index import ManifestMismatchError

    with pytest.raises(ManifestMismatchError):
        settings.weaviate_manifest()


def test_weaviate_manifest_is_none_when_unconfigured() -> None:
    assert Settings().weaviate_manifest() is None


def test_safety_examples_resolves_the_reviewed_route_bank(tmp_path) -> None:
    explicit = tmp_path / "examples-dev.yaml"
    explicit.write_text("examples: []\n", encoding="utf-8")
    assert Settings(safety_examples_path=explicit).safety_examples() == explicit
    # checkout default resolves when the file exists (repo checkout)
    settings = Settings()
    assert settings.safety_examples().name == "examples-dev.yaml"


def test_build_retrieval_profile_maps_every_tuning_setting() -> None:
    settings = Settings(
        retrieval_profile="lexical-baseline-v1",
        retrieval_limit=6,
        query_planning="section",
        query_planning_candidate_depth=12,
        query_planning_variant_weight=0.5,
        query_planning_rrf_k=30,
    )
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, LexicalBaselineProfileV1)
    assert profile.retrieval_limit == 6
    assert profile.query_planning_mode == "section"
    assert profile.query_planning_candidate_depth == 12
    assert profile.query_planning_variant_weight == 0.5
    assert profile.query_planning_rrf_k == 30


def test_build_retrieval_profile_defaults_match_direct_construction() -> None:
    settings = Settings()
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    assert profile == WeaviateHybridRerankedProfileV1(
        retrieval_limit=settings.retrieval_limit,
        embedding=profile.embedding,
        reranker=profile.reranker,
        index=profile.index,
        hybrid_alpha=settings.hybrid_alpha,
        bm25f_properties=settings.bm25f_properties,
        vector_threshold=settings.hybrid_vector_threshold,
        candidate_depth=settings.hybrid_candidate_depth,
        rerank_depth=settings.retrieval_limit,
        final_depth=settings.retrieval_limit,
        rrf_k=settings.hybrid_rrf_k,
        original_query_weight=1.0,
        rewritten_query_weight=settings.hybrid_variant_weight,
    )


def test_semantic_safety_requires_a_pinned_classifier() -> None:
    # The reviewed defaults pin the classifier, so the flag alone is valid;
    # an explicit None still fails closed.
    with pytest.raises(ValidationError, match="requires SEMANTIC_CLASSIFIER_MODEL"):
        Settings(semantic_safety_enabled=True, semantic_classifier_model=None)
    with pytest.raises(ValidationError, match="requires SEMANTIC_CLASSIFIER_MODEL"):
        Settings(
            semantic_safety_enabled=True,
            semantic_classifier_model=None,
            semantic_classifier_revision=None,
        )
    with pytest.raises(ValidationError):
        Settings(
            semantic_safety_enabled=True,
            semantic_classifier_model="semantic-intent-v1",
            semantic_classifier_revision="not-a-revision",
        )


def test_semantic_safety_defaults_match_the_reviewed_route_bank() -> None:
    settings = Settings(semantic_safety_enabled=True)
    assert settings.semantic_classifier_model == "local-vocabulary-encoder-v1"
    assert settings.semantic_classifier_revision == (
        "43219020c534f35dea94e89b954d6c73b5dcf852191cf817481779821673aef2"
    )
    assert settings.semantic_strategy == "exemplar"
    assert settings.semantic_winner_margin == 0.015
    assert settings.semantic_class_thresholds == {
        "urgent_event": 0.35,
        "personal_medication_action": 0.35,
        "personal_health_interpretation": 0.3,
        "treatment_selection": 0.3,
        "factual_monograph_question": 0.3,
        "source_framed_fact": 0.3,
        "logistics_or_handling": 0.3,
    }


def test_build_safety_config_discriminates_on_mode() -> None:
    # The runtime default enables semantic safety; an explicit off builds
    # the deterministic-only configuration.
    assert Settings(semantic_safety_enabled=False).build_safety_config() == (
        DeterministicSafetyConfig()
    )
    assert Settings().build_safety_config().mode == "semantic-enhanced"

    enhanced = Settings(
        semantic_safety_enabled=True,
        semantic_classifier_model="semantic-intent-v1",
        semantic_classifier_revision=_REVISION,
        semantic_confidence_floor=0.8,
        semantic_route_version="route-bank-v1",
        semantic_winner_margin=0.05,
        semantic_class_thresholds={"personal_medication_action": 0.4},
    ).build_safety_config()
    assert isinstance(enhanced, SemanticEnhancedSafetyConfig)
    assert enhanced.classifier == SemanticClassifierModel(
        model_id="semantic-intent-v1", model_revision=_REVISION
    )
    assert enhanced.confidence_floor == 0.8
    assert enhanced.route_bank.route_version == "route-bank-v1"
    assert enhanced.route_bank.strategy == "exemplar"
    assert enhanced.route_bank.winner_margin == 0.05
    assert enhanced.route_bank.class_thresholds == {SemanticIntent.PERSONAL_MEDICATION_ACTION: 0.4}
    assert enhanced.embedding_service_url is None


def test_semantic_confidence_floor_is_finite_and_bounded() -> None:
    for value in (math.inf, math.nan, -0.1, 1.1):
        with pytest.raises(ValidationError):
            Settings(semantic_confidence_floor=value)


def test_build_generator_config_discriminates_on_kind() -> None:
    assert Settings(generator="extractive").build_generator_config() == (
        ExtractiveGeneratorConfig()
    )
    openai_config = Settings(
        generator="openai", openai_api_key="test-key", openai_model="gpt-4o-mini"
    ).build_generator_config()
    assert isinstance(openai_config, OpenAIGeneratorConfig)
    assert openai_config.api_key == "test-key"
    assert openai_config.model == "gpt-4o-mini"


def test_build_generator_config_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings(generator="openai").build_generator_config()
    with pytest.raises(ValueError, match="GENERATOR"):
        Settings(generator="unknown").build_generator_config()
