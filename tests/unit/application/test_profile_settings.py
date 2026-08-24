"""Discriminated settings contracts: profiles, safety, and generator configs."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.profiles import (
    LexicalBaselineProfileV1,
    WeaviateHybridRerankedProfileV1,
)
from healthcare_rag.settings import (
    ExtractiveGeneratorConfig,
    OpenAIGeneratorConfig,
    Settings,
)

_REVISION = "a" * 40


def test_default_settings_select_the_semantic_profile() -> None:
    settings = Settings()
    assert settings.retrieval_profile == "weaviate-hybrid-v1"
    assert settings.semantic_safety_enabled is True
    assert settings.semantic_confidence_floor == 0.55


def test_weaviate_profile_selection_builds_the_primary_profile() -> None:
    settings = Settings(retrieval_profile="weaviate-hybrid-v1")
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    assert profile.kind == "weaviate-hybrid-v1"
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


def test_semantic_safety_requires_a_pinned_classifier() -> None:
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


def test_semantic_confidence_floor_is_finite_and_bounded() -> None:
    for value in (math.inf, math.nan, -0.1, 1.1):
        with pytest.raises(ValidationError):
            Settings(semantic_confidence_floor=value)


def test_build_generator_config_discriminates_on_kind() -> None:
    assert Settings(generator="extractive").build_generator_config() == ExtractiveGeneratorConfig()
    openai_config = Settings(
        generator="openai", openai_api_key="test-key", openai_model="gpt-4o-mini"
    ).build_generator_config()
    assert isinstance(openai_config, OpenAIGeneratorConfig)
    assert openai_config.api_key == "test-key"
    assert openai_config.model == "gpt-4o-mini"
