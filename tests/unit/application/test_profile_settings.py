"""Discriminated settings contracts: profiles, safety, and generator configs."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.profiles import LexicalBaselineProfileV1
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


def test_default_settings_select_the_lexical_baseline_profile() -> None:
    settings = Settings()
    assert settings.retrieval_profile == "lexical-baseline-v1"
    assert settings.semantic_safety_enabled is False
    assert settings.semantic_confidence_floor == 0.55


def test_weaviate_profile_selection_fails_closed_at_construction() -> None:
    with pytest.raises(ValidationError, match="not implemented"):
        Settings(retrieval_profile="weaviate-hybrid-reranked-v1")


def test_build_retrieval_profile_maps_every_tuning_setting() -> None:
    settings = Settings(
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
    assert settings.build_retrieval_profile() == LexicalBaselineProfileV1(
        retrieval_limit=settings.retrieval_limit,
        query_planning_mode=settings.query_planning,
        query_planning_candidate_depth=settings.query_planning_candidate_depth,
        query_planning_variant_weight=settings.query_planning_variant_weight,
        query_planning_rrf_k=settings.query_planning_rrf_k,
    )


def test_semantic_safety_requires_a_pinned_classifier() -> None:
    with pytest.raises(ValidationError, match="requires SEMANTIC_CLASSIFIER_MODEL"):
        Settings(semantic_safety_enabled=True)
    with pytest.raises(ValidationError, match="requires SEMANTIC_CLASSIFIER_MODEL"):
        Settings(
            semantic_safety_enabled=True,
            semantic_classifier_model="semantic-intent-v1",
        )
    with pytest.raises(ValidationError):
        Settings(
            semantic_safety_enabled=True,
            semantic_classifier_model="semantic-intent-v1",
            semantic_classifier_revision="not-a-revision",
        )


def test_build_safety_config_discriminates_on_mode() -> None:
    settings = Settings()
    assert settings.build_safety_config() == DeterministicSafetyConfig()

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
    assert enhanced.route_bank.strategy == "centroid"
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
