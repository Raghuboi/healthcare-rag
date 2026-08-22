"""Hand-calculated reciprocal-rank fusion contracts."""

import pytest

from healthcare_rag.retrieval.dense import RankedCandidate
from healthcare_rag.retrieval.fusion import reciprocal_rank_fusion


def _candidate(evidence_id: str, rank: int, backend: str) -> RankedCandidate:
    return RankedCandidate(
        evidence_id=evidence_id,
        source_rank=rank,
        raw_score=10.0 - rank,
        normalized_score=0.5,
        backend=backend,
    )


def test_rrf_matches_hand_calculation() -> None:
    result = reciprocal_rank_fusion(
        {
            "bm25": (_candidate("a", 1, "bm25"), _candidate("b", 2, "bm25")),
            "dense": (_candidate("b", 1, "dense"), _candidate("c", 2, "dense")),
        },
        rrf_k=60,
        weights={"bm25": 1.0, "dense": 1.0},
        candidate_depth=2,
    )
    assert [item.evidence_id for item in result] == ["b", "a", "c"]
    assert result[0].raw_score == pytest.approx(1 / 62 + 1 / 61)
    assert result[0].backend == "rrf"


def test_rrf_weights_and_evidence_id_tie_break() -> None:
    result = reciprocal_rank_fusion(
        {
            "bm25": (_candidate("z", 1, "bm25"),),
            "dense": (_candidate("a", 1, "dense"),),
        },
        rrf_k=10,
        weights={"bm25": 1.0, "dense": 1.0},
        candidate_depth=1,
    )
    assert [item.evidence_id for item in result] == ["a", "z"]


def test_rrf_rejects_missing_backend_list() -> None:
    with pytest.raises(ValueError, match="same backends"):
        reciprocal_rank_fusion(
            {"bm25": (_candidate("a", 1, "bm25"),)},
            rrf_k=60,
            weights={"bm25": 1.0, "dense": 1.0},
            candidate_depth=20,
        )


def test_rrf_rejects_duplicate_or_incorrect_source_ranks() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion(
            {
                "bm25": (_candidate("a", 1, "bm25"), _candidate("a", 2, "bm25")),
                "dense": (_candidate("b", 1, "dense"),),
            },
            rrf_k=60,
            weights={"bm25": 1.0, "dense": 1.0},
            candidate_depth=20,
        )
    with pytest.raises(ValueError, match="contiguous"):
        reciprocal_rank_fusion(
            {
                "bm25": (_candidate("a", 2, "bm25"),),
                "dense": (_candidate("b", 1, "dense"),),
            },
            rrf_k=60,
            weights={"bm25": 1.0, "dense": 1.0},
            candidate_depth=20,
        )


def test_rrf_rejects_non_positive_rank_constant_or_depth() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            {"bm25": (_candidate("a", 1, "bm25"),)},
            rrf_k=0,
            weights={"bm25": 1.0},
            candidate_depth=20,
        )
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            {"bm25": (_candidate("a", 1, "bm25"),)},
            rrf_k=60,
            weights={"bm25": 1.0},
            candidate_depth=0,
        )


def test_rrf_rejects_empty_ranking() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        reciprocal_rank_fusion(
            {"bm25": (), "dense": (_candidate("b", 1, "dense"),)},
            rrf_k=60,
            weights={"bm25": 1.0, "dense": 1.0},
            candidate_depth=20,
        )


def test_rrf_rejects_non_positive_weight() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            {"bm25": (_candidate("a", 1, "bm25"),)},
            rrf_k=60,
            weights={"bm25": 0.0},
            candidate_depth=20,
        )


def test_rrf_rejects_backend_label_mismatch() -> None:
    with pytest.raises(ValueError, match="label mismatch"):
        reciprocal_rank_fusion(
            {"bm25": (_candidate("a", 1, "dense"),)},
            rrf_k=60,
            weights={"bm25": 1.0},
            candidate_depth=20,
        )
