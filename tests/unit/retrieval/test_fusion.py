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
    assert [item.evidence_id for item in result] == ["bbb-0000002", "aaa-0000001", "ccc-0000003"]
    assert result[0].score == pytest.approx(1 / 62 + 0.25 / 61)
    swapped = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(0.25, 1.0), candidate_depth=2
    )
    assert [item.evidence_id for item in swapped] == ["bbb-0000002", "ccc-0000003", "aaa-0000001"]


def test_rrf_dedupes_and_breaks_ties_by_evidence_id() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("aaa-0000001"), _evidence("ccc-0000003"))
    result = reciprocal_rank_fusion(
        (first, second), rrf_k=60, weights=(1.0, 1.0), candidate_depth=2
    )
    ids = [item.evidence_id for item in result]
    assert ids == ["aaa-0000001", "bbb-0000002", "ccc-0000003"]
    assert len(ids) == len(set(ids))


def test_rrf_rejects_duplicate_evidence_within_one_ranking() -> None:
    duplicate = (_evidence("aaa-0000001"), _evidence("aaa-0000001"))
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion((duplicate,), rrf_k=60, weights=(1.0,), candidate_depth=2)
