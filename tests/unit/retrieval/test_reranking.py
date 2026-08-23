"""Reranking score application and reranker protocol contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.reranking import (
    RerankClient,
    RerankScore,
    apply_rerank_scores,
)


def _evidence(evidence_id: str, score: float = 0.0) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="r" * 16,
        page_numbers=(3,),
        text="Synthetic monograph text.",
        score=score,
    )


def test_rerank_score_accepts_valid_values() -> None:
    score = RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=2.5)
    assert score.raw_score == 2.5


def test_rerank_score_rejects_invalid_rank_and_non_finite_score() -> None:
    with pytest.raises(ValidationError):
        RerankScore(evidence_id="evidence-0001", source_rank=0, raw_score=1.0)
    for value in (math.inf, math.nan):
        with pytest.raises(ValidationError):
            RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=value)


def test_apply_rerank_scores_reorders_bounded_prefix_and_keeps_tail() -> None:
    candidates = (
        _evidence("evidence-0001"),
        _evidence("evidence-0002"),
        _evidence("evidence-0003"),
    )
    scores = (
        RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=0.1),
        RerankScore(evidence_id="evidence-0002", source_rank=2, raw_score=5.0),
    )
    output = apply_rerank_scores(candidates, scores, rerank_depth=2)
    assert [item.evidence_id for item in output] == [
        "evidence-0002",
        "evidence-0001",
        "evidence-0003",
    ]
    assert output[0].score > output[1].score
    assert 0 < output[0].score <= 1  # sigmoid-bounded diagnostic


def test_apply_rerank_scores_breaks_ties_by_evidence_id() -> None:
    candidates = (
        _evidence("evidence-0002"),
        _evidence("evidence-0001"),
    )
    scores = (
        RerankScore(evidence_id="evidence-0002", source_rank=1, raw_score=1.0),
        RerankScore(evidence_id="evidence-0001", source_rank=2, raw_score=1.0),
    )
    output = apply_rerank_scores(candidates, scores, rerank_depth=2)
    assert [item.evidence_id for item in output] == ["evidence-0001", "evidence-0002"]


def test_apply_rerank_scores_preserves_identity_on_empty_input() -> None:
    assert apply_rerank_scores((), (), rerank_depth=4) == ()
    with pytest.raises(ValueError, match="invented"):
        apply_rerank_scores(
            (),
            (RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=1.0),),
            rerank_depth=4,
        )


def test_apply_rerank_scores_rejects_invented_and_dropped_ids() -> None:
    candidates = (_evidence("evidence-0001"), _evidence("evidence-0002"))
    invented = (
        RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=1.0),
        RerankScore(evidence_id="evidence-9999", source_rank=2, raw_score=2.0),
    )
    with pytest.raises(ValueError, match="introduced or dropped"):
        apply_rerank_scores(candidates, invented, rerank_depth=2)
    dropped = (RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=1.0),)
    with pytest.raises(ValueError, match="introduced or dropped"):
        apply_rerank_scores(candidates, dropped, rerank_depth=2)


def test_apply_rerank_scores_rejects_duplicate_and_drifting_ranks() -> None:
    candidates = (_evidence("evidence-0001"), _evidence("evidence-0002"))
    duplicates = (
        RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=1.0),
        RerankScore(evidence_id="evidence-0001", source_rank=2, raw_score=2.0),
    )
    with pytest.raises(ValueError, match="duplicate"):
        apply_rerank_scores(candidates, duplicates, rerank_depth=2)
    drifted = (
        RerankScore(evidence_id="evidence-0001", source_rank=1, raw_score=1.0),
        RerankScore(evidence_id="evidence-0002", source_rank=9, raw_score=2.0),
    )
    with pytest.raises(ValueError, match="source ranks"):
        apply_rerank_scores(candidates, drifted, rerank_depth=2)


def test_apply_rerank_scores_rejects_duplicate_candidates_and_bad_depth() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        apply_rerank_scores(
            (_evidence("evidence-0001"), _evidence("evidence-0001")), (), rerank_depth=2
        )
    with pytest.raises(ValueError, match="positive"):
        apply_rerank_scores((), (), rerank_depth=0)


class _NoopRerankClient:
    """No-op RerankClient stand-in: one zero score per input text."""

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        return tuple(0.0 for _ in texts)


def test_rerank_client_protocol_accepts_a_noop_fake() -> None:
    assert isinstance(_NoopRerankClient(), RerankClient)


@pytest.mark.asyncio
async def test_noop_rerank_client_returns_one_score_per_text() -> None:
    scores = await _NoopRerankClient().rerank("storage", ("one", "two", "three"))
    assert scores == (0.0, 0.0, 0.0)
