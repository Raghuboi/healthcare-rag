"""Hand-calculated contracts for the single weighted-RRF primitive."""

from __future__ import annotations

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.fusion import reciprocal_rank_fusion


def _evidence(evidence_id: str) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="revision-001",
        page_numbers=(1,),
        text="synthetic evidence text",
        score=1.0,
    )


def test_rrf_matches_hand_calculation_and_weights() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("bbb-0000002"), _evidence("ccc-0000003"))
    result = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(1.0, 0.25), candidate_depth=2
    )
    assert [item.evidence_id for item in result] == [
        "bbb-0000002",
        "aaa-0000001",
        "ccc-0000003",
    ]
    assert result[0].score == pytest.approx(1 / 62 + 0.25 / 61)
    # first-list weighting must beat second-list weighting for the shared item
    swapped = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(0.25, 1.0), candidate_depth=2
    )
    assert [item.evidence_id for item in swapped] == [
        "bbb-0000002",
        "ccc-0000003",
        "aaa-0000001",
    ]


def test_rrf_dedupes_and_breaks_ties_by_evidence_id() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("aaa-0000001"), _evidence("ccc-0000003"))
    result = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(1.0, 1.0), candidate_depth=2
    )
    ids = [item.evidence_id for item in result]
    assert ids == ["aaa-0000001", "bbb-0000002", "ccc-0000003"]
    assert len(ids) == len(set(ids))


def test_rrf_preserves_first_occurrence_authority() -> None:
    first = (_evidence("aaa-0000001"),)
    second = (_evidence("aaa-0000001"),)
    result = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(1.0, 0.25), candidate_depth=1
    )
    assert len(result) == 1
    assert result[0].evidence_id == "aaa-0000001"
    assert result[0].text == "synthetic evidence text"


def test_rrf_returns_empty_when_all_rankings_empty() -> None:
    result = reciprocal_rank_fusion(((), ()), rrf_k=60, weights=(1.0, 0.25), candidate_depth=20)
    assert result == ()


def test_rrf_respects_candidate_depth() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"), _evidence("ccc-0000003"))
    result = reciprocal_rank_fusion((first,), rrf_k=60, weights=(1.0,), candidate_depth=2)
    assert [item.evidence_id for item in result] == ["aaa-0000001", "bbb-0000002"]


def test_rrf_validates_inputs() -> None:
    ranking = (_evidence("aaa-0000001"),)
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion((ranking,), rrf_k=0, weights=(1.0,), candidate_depth=2)
    with pytest.raises(ValueError, match="candidate_depth"):
        reciprocal_rank_fusion((ranking,), rrf_k=60, weights=(1.0,), candidate_depth=0)
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion((ranking,), rrf_k=60, weights=(-1.0,), candidate_depth=2)
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion((ranking,), rrf_k=60, weights=(float("inf"),), candidate_depth=2)
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion((ranking,), rrf_k=60, weights=(True,), candidate_depth=2)
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion((ranking,), rrf_k=60, weights=(1.0, 1.0), candidate_depth=2)
    with pytest.raises(ValueError, match="rankings"):
        reciprocal_rank_fusion((), rrf_k=60, weights=(), candidate_depth=2)


def test_rrf_rejects_duplicate_evidence_within_one_ranking() -> None:
    duplicate = (_evidence("aaa-0000001"), _evidence("aaa-0000001"))
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion((duplicate,), rrf_k=60, weights=(1.0,), candidate_depth=2)
