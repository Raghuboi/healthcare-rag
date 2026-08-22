"""Bounded reranking identity, ties, and config tests."""

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.reranking import (
    RerankerConfig,
    RerankScore,
    apply_rerank_scores,
)


def _evidence(evidence_id: str) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="rev",
        text=f"authority-{evidence_id}",
        score=0,
    )


def _config() -> RerankerConfig:
    return RerankerConfig.model_validate(
        {
            "schema_version": 1,
            "id": "fixture",
            "model_id": "fixture/model",
            "model_revision": "a" * 40,
            "library": "sentence-transformers",
            "library_version": "6.0.0",
            "max_length": 512,
            "batch_size": 4,
            "candidate_depth": 3,
            "rerank_depth": 2,
            "final_depth": 1,
            "required": False,
            "outage_behavior": "fallback",
            "latency_budget_ms": 250.0,
        }
    )


def test_empty_and_small_lists_preserve_identity() -> None:
    assert apply_rerank_scores((), (), rerank_depth=2) == ()
    candidates = (_evidence("evidence-a"),)
    result = apply_rerank_scores(
        candidates,
        (RerankScore("evidence-a", 1, 2.0),),
        rerank_depth=2,
    )
    assert [item.evidence_id for item in result] == ["evidence-a"]


def test_ties_use_evidence_id_and_tail_stays_in_order() -> None:
    candidates = (
        _evidence("evidence-b"),
        _evidence("evidence-a"),
        _evidence("evidence-c"),
    )
    result = apply_rerank_scores(
        candidates,
        (
            RerankScore("evidence-b", 1, 1.0),
            RerankScore("evidence-a", 2, 1.0),
        ),
        rerank_depth=2,
    )
    assert [item.evidence_id for item in result] == [
        "evidence-a",
        "evidence-b",
        "evidence-c",
    ]


def test_invented_dropped_duplicate_and_rank_drift_fail_closed() -> None:
    candidates = (_evidence("evidence-a"), _evidence("evidence-b"))
    with pytest.raises(ValueError, match="introduced or dropped"):
        apply_rerank_scores(
            candidates,
            (RerankScore("invented", 1, 1.0), RerankScore("evidence-b", 2, 0.0)),
            rerank_depth=2,
        )
    with pytest.raises(ValueError, match="duplicate"):
        apply_rerank_scores(
            candidates,
            (RerankScore("evidence-a", 1, 1.0), RerankScore("evidence-a", 2, 0.0)),
            rerank_depth=2,
        )
    with pytest.raises(ValueError, match="source ranks"):
        apply_rerank_scores(
            candidates,
            (RerankScore("evidence-a", 2, 1.0), RerankScore("evidence-b", 3, 0.0)),
            rerank_depth=2,
        )


def test_config_is_fingerprinted_and_outage_policy_is_consistent() -> None:
    config = _config()
    assert config.fingerprint != config.model_copy(update={"max_length": 256}).fingerprint
    with pytest.raises(ValueError, match="required reranker"):
        RerankerConfig.model_validate(
            {**config.model_dump(mode="json"), "required": True, "outage_behavior": "fallback"}
        )
    with pytest.raises(ValueError, match="final_depth"):
        RerankerConfig.model_validate(
            {**config.model_dump(mode="json"), "final_depth": 3, "rerank_depth": 2}
        )
    with pytest.raises(ValueError, match="optional reranker"):
        RerankerConfig.model_validate(
            {**config.model_dump(mode="json"), "outage_behavior": "abstain"}
        )


def test_extreme_scores_are_bounded_and_invalid_inputs_fail_closed() -> None:
    candidates = (_evidence("evidence-a"), _evidence("evidence-b"))
    result = apply_rerank_scores(
        candidates,
        (
            RerankScore("evidence-a", 1, -1000.0),
            RerankScore("evidence-b", 2, 1000.0),
        ),
        rerank_depth=2,
    )
    assert [item.score for item in result] == [1.0, 0.0]
    with pytest.raises(ValueError, match="invented"):
        apply_rerank_scores((), (RerankScore("invented", 1, 0.0),), rerank_depth=1)
    with pytest.raises(ValueError, match="duplicate evidence"):
        apply_rerank_scores((_evidence("evidence-a"), _evidence("evidence-a")), (), rerank_depth=1)
    with pytest.raises(ValueError, match="positive"):
        apply_rerank_scores(candidates, (), rerank_depth=0)
