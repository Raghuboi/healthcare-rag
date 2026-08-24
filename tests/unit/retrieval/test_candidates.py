"""Candidate value and model/index identity contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.retrieval.candidates import (
    CandidateHit,
)

_REVISION = "a" * 40


def _hit(**overrides: object) -> CandidateHit:
    values: dict[str, object] = {
        "evidence_id": "evidence-0001",
        "source": "sparse",
        "source_rank": 1,
        "raw_score": 3.5,
        "normalized_score": 0.7,
    }
    values.update(overrides)
    return CandidateHit(**values)


@pytest.mark.parametrize("score", [math.inf, -math.inf, math.nan])
def test_candidate_hit_rejects_non_finite_raw_score(score: float) -> None:
    with pytest.raises(ValidationError):
        _hit(raw_score=score)


def test_candidate_hit_is_frozen() -> None:
    hit = _hit()
    with pytest.raises(ValidationError):
        hit.evidence_id = "evidence-0002"




