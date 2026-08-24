"""Profile vocabulary, fingerprint, and validation contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.profiles import (
    LexicalBaselineProfileV1,
    WeaviateHybridProfileV1,
)

_REVISION = "a" * 40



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



class _NoopEmbeddingClient:
    """No-op EmbeddingClient stand-in: one zero vector per input text."""

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple((0.0, 0.0, 0.0) for _ in texts)


