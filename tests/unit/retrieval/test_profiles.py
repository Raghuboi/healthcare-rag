"""Profile vocabulary, fingerprint, and validation contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import TypeAdapter, ValidationError

from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    RerankerModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.profiles import (
    PROFILE_IDS,
    EmbeddingClient,
    LexicalBaselineProfileV1,
    RetrievalProfile,
    WeaviateHybridRerankedProfileV1,
    profile_fingerprint,
)
from healthcare_rag.retrieval.query_planning import (
    RRF_K,
    VARIANT_WEIGHT,
    planner_sha256,
)
from healthcare_rag.settings import Settings

_REVISION = "a" * 40


def test_profile_vocabulary_names_both_profiles() -> None:
    assert PROFILE_IDS == ("lexical-baseline-v1", "weaviate-hybrid-reranked-v1")


def test_lexical_profile_defaults_match_the_accepted_runtime() -> None:
    profile = LexicalBaselineProfileV1()
    assert profile.kind == "lexical-baseline-v1"
    assert profile.retrieval_limit == Settings().retrieval_limit == 4
    assert profile.query_planning_mode == Settings().query_planning == "full"
    assert profile.query_planning_candidate_depth == 20
    assert profile.query_planning_variant_weight == VARIANT_WEIGHT == 0.25
    assert profile.query_planning_rrf_k == RRF_K == 60
    assert profile.bm25_k1 == 1.2
    assert profile.bm25_b == 0.75
    assert profile.planner_fingerprint == planner_sha256()


def test_lexical_profile_fingerprint_is_deterministic_and_sensitive() -> None:
    base = LexicalBaselineProfileV1()
    assert base.fingerprint == base.fingerprint
    changed = base.model_copy(update={"retrieval_limit": 5})
    assert changed.fingerprint != base.fingerprint
    planner_changed = base.model_copy(update={"planner_fingerprint": "b" * 64})
    assert planner_changed.fingerprint != base.fingerprint


def test_lexical_profile_fingerprint_inputs_name_every_setting() -> None:
    profile = LexicalBaselineProfileV1()
    assert set(profile.fingerprint_inputs) == set(profile.model_dump(mode="json"))
    assert profile.fingerprint == profile_fingerprint(profile.fingerprint_inputs)


@pytest.mark.parametrize("weight", [0.0, -0.25, 1.1, math.inf, math.nan])
def test_lexical_profile_rejects_invalid_weights(weight: float) -> None:
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(query_planning_variant_weight=weight)


def test_lexical_profile_rejects_invalid_bm25_and_depth_settings() -> None:
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(bm25_k1=0.0)
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(bm25_b=1.5)
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(query_planning_mode="semantic")
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(query_planning_candidate_depth=0)
    with pytest.raises(ValidationError):
        LexicalBaselineProfileV1(query_planning_rrf_k=0)


def _weaviate_profile(**overrides: object) -> WeaviateHybridRerankedProfileV1:
    values: dict[str, object] = {
        "embedding": EmbeddingModelIdentity(
            model_id="all-MiniLM-L6-v2", model_revision=_REVISION, dimension=384
        ),
        "reranker": RerankerModelIdentity(model_id="cross-encoder", model_revision=_REVISION),
        "index": VectorIndexIdentity(index_name="monograph_chunks", vectorizer="none"),
        "hybrid_alpha": 0.5,
        "candidate_depth": 20,
        "rerank_depth": 10,
        "final_depth": 4,
        "rrf_k": 60,
        "original_query_weight": 1.0,
        "rewritten_query_weight": 0.25,
    }
    values.update(overrides)
    return WeaviateHybridRerankedProfileV1(**values)


def test_weaviate_profile_validates_depth_ladder() -> None:
    profile = _weaviate_profile()
    assert profile.kind == "weaviate-hybrid-reranked-v1"
    assert profile.final_depth <= profile.rerank_depth <= profile.candidate_depth
    with pytest.raises(ValidationError):
        _weaviate_profile(rerank_depth=25)
    with pytest.raises(ValidationError):
        _weaviate_profile(final_depth=11)
    with pytest.raises(ValidationError):
        _weaviate_profile(candidate_depth=5, rerank_depth=10)


@pytest.mark.parametrize("alpha", [-0.01, 1.01, math.inf, math.nan])
def test_weaviate_profile_rejects_invalid_hybrid_alpha(alpha: float) -> None:
    with pytest.raises(ValidationError):
        _weaviate_profile(hybrid_alpha=alpha)


@pytest.mark.parametrize("weight", [0.0, math.inf, math.nan])
def test_weaviate_profile_rejects_invalid_query_weights(weight: float) -> None:
    with pytest.raises(ValidationError):
        _weaviate_profile(original_query_weight=weight)
    with pytest.raises(ValidationError):
        _weaviate_profile(rewritten_query_weight=weight)


def test_weaviate_profile_requires_explicit_fusion_constants() -> None:
    # No pre-bake-off defaults: the fusion constants must be named by the
    # adapter's configuration, never silently defaulted before the bake-off.
    base = {
        "embedding": EmbeddingModelIdentity(
            model_id="all-MiniLM-L6-v2", model_revision=_REVISION, dimension=384
        ),
        "reranker": RerankerModelIdentity(model_id="cross-encoder", model_revision=_REVISION),
        "index": VectorIndexIdentity(index_name="monograph_chunks", vectorizer="none"),
        "hybrid_alpha": 0.5,
        "candidate_depth": 20,
        "rerank_depth": 10,
        "final_depth": 4,
    }
    with pytest.raises(ValidationError):
        WeaviateHybridRerankedProfileV1(**base)
    with pytest.raises(ValidationError):
        WeaviateHybridRerankedProfileV1(**base, rrf_k=60, original_query_weight=1.0)
    with pytest.raises(ValidationError):
        WeaviateHybridRerankedProfileV1(**base, rrf_k=60, rewritten_query_weight=0.25)


def test_weaviate_profile_fingerprint_is_deterministic_and_sensitive() -> None:
    profile = _weaviate_profile()
    assert profile.fingerprint == profile.fingerprint
    changed = profile.model_copy(update={"hybrid_alpha": 0.7})
    assert changed.fingerprint != profile.fingerprint
    identity_changed = profile.model_copy(
        update={
            "embedding": EmbeddingModelIdentity(
                model_id="other-model", model_revision=_REVISION, dimension=768
            )
        }
    )
    assert identity_changed.fingerprint != profile.fingerprint


def test_retrieval_profile_discriminated_union_parses_by_kind() -> None:
    adapter = TypeAdapter(RetrievalProfile)
    lexical = adapter.validate_python({"kind": "lexical-baseline-v1", "retrieval_limit": 6})
    assert isinstance(lexical, LexicalBaselineProfileV1)
    assert lexical.retrieval_limit == 6
    weaviate = adapter.validate_python(_weaviate_profile().model_dump(mode="json"))
    assert isinstance(weaviate, WeaviateHybridRerankedProfileV1)
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "bm25-planned-v1"})


class _NoopEmbeddingClient:
    """No-op EmbeddingClient stand-in: one zero vector per input text."""

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple((0.0, 0.0, 0.0) for _ in texts)


def test_embedding_client_protocol_accepts_a_noop_fake() -> None:
    assert isinstance(_NoopEmbeddingClient(), EmbeddingClient)


def test_embedding_client_protocol_rejects_a_non_conforming_object() -> None:
    class NotAClient:
        pass

    assert not isinstance(NotAClient(), EmbeddingClient)
