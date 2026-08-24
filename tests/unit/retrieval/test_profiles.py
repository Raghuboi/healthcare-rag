"""Profile vocabulary, fingerprint, and validation contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import TypeAdapter, ValidationError

from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.profiles import (
    PROFILE_IDS,
    EmbeddingClient,
    LexicalBaselineProfileV1,
    RetrievalProfile,
    WeaviateHybridProfileV1,
)

_REVISION = "a" * 40


def test_profile_vocabulary_names_both_profiles() -> None:
    assert PROFILE_IDS == ("lexical-baseline-v1", "weaviate-hybrid-v1")


def test_lexical_profile_fingerprint_is_deterministic_and_sensitive() -> None:
    base = LexicalBaselineProfileV1()
    assert base.fingerprint == base.fingerprint
    changed = base.model_copy(update={"retrieval_limit": 5})
    assert changed.fingerprint != base.fingerprint
    planner_changed = base.model_copy(update={"planner_fingerprint": "b" * 64})
    assert planner_changed.fingerprint != base.fingerprint


def _weaviate_profile(**overrides: object) -> WeaviateHybridProfileV1:
    values: dict[str, object] = {
        "embedding": EmbeddingModelIdentity(
            model_id="all-MiniLM-L6-v2", model_revision=_REVISION, dimension=384
        ),
        "index": VectorIndexIdentity(index_name="monograph_chunks", vectorizer="none"),
        "hybrid_alpha": 0.5,
        "candidate_depth": 20,
        "final_depth": 4,
        "rrf_k": 60,
        "original_query_weight": 1.0,
        "rewritten_query_weight": 0.25,
    }
    values.update(overrides)
    return WeaviateHybridProfileV1(**values)


def test_weaviate_profile_validates_depth_ladder() -> None:
    profile = _weaviate_profile()
    assert profile.kind == "weaviate-hybrid-v1"
    assert profile.final_depth <= profile.candidate_depth
    with pytest.raises(ValidationError):
        _weaviate_profile(final_depth=21)
    with pytest.raises(ValidationError):
        _weaviate_profile(candidate_depth=3, final_depth=4)


def test_weaviate_profile_carries_no_reranker_identity() -> None:
    """The shipped profile never includes the learned reranker.

    The rerank experiment (``scripts/measure_rerank.py``) is deliberately
    outside the profile, so the profile fingerprint and the shipped runtime
    carry no reranker identity or knobs.
    """
    profile = _weaviate_profile()
    dumped = profile.model_dump()
    assert "reranker" not in dumped
    for knob in (
        "rerank_depth",
        "rerank_blend_weight",
        "rerank_blend_mode",
        "top_rank_protection",
        "diversity_max_per_section",
    ):
        assert knob not in dumped


@pytest.mark.parametrize("alpha", [-0.01, math.inf])
def test_weaviate_profile_rejects_invalid_hybrid_alpha(alpha: float) -> None:
    with pytest.raises(ValidationError):
        _weaviate_profile(hybrid_alpha=alpha)


@pytest.mark.parametrize("weight", [0.0, math.inf])
def test_weaviate_profile_rejects_invalid_query_weights(weight: float) -> None:
    with pytest.raises(ValidationError):
        _weaviate_profile(original_query_weight=weight)
    with pytest.raises(ValidationError):
        _weaviate_profile(rewritten_query_weight=weight)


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
    weaviate = adapter.validate_python(_weaviate_profile().model_dump())
    assert isinstance(weaviate, WeaviateHybridProfileV1)
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "bm25-planned-v1"})


class _NoopEmbeddingClient:
    """No-op EmbeddingClient stand-in: one zero vector per input text."""

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple((0.0, 0.0, 0.0) for _ in texts)


def test_embedding_client_protocol_rejects_a_non_conforming_object() -> None:

    class NotAClient:
        pass

    assert not isinstance(NotAClient(), EmbeddingClient)
