"""Hand-computed ranking metric formula tests."""

from __future__ import annotations

import math

import pytest

from evals.metrics.ranking import (
    GoldLabel,
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
)

GOLD = (
    GoldLabel(chunk_ids=frozenset({"a"}), relevance=3),
    GoldLabel(chunk_ids=frozenset({"c"}), relevance=2),
    GoldLabel(chunk_ids=frozenset({"f"}), relevance=1),
)
RANKED = ("a", "b", "c", "d", "e")


def test_hit_at_k() -> None:
    assert hit_at_k(RANKED, GOLD, 1) == 1.0
    assert hit_at_k(RANKED, GOLD, 3) == 1.0
    assert hit_at_k(RANKED, GOLD, 5) == 1.0
    assert hit_at_k(("x", "y", "z"), GOLD, 5) == 0.0
    assert hit_at_k((), GOLD, 5) == 0.0
    assert hit_at_k(RANKED, (), 5) == 0.0


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, GOLD, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, GOLD, 5) == pytest.approx(2 / 3)
    assert recall_at_k(("b", "c"), GOLD, 5) == pytest.approx(1 / 3)
    assert recall_at_k((), GOLD, 5) == pytest.approx(0.0)


def test_ndcg_at_k_hand_calculated() -> None:
    dcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(4)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert ndcg_at_k(RANKED, GOLD, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, GOLD, 10) == pytest.approx(dcg / idcg)
    dcg_2 = (2**3 - 1) / math.log2(2)
    idcg_2 = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert ndcg_at_k(RANKED, GOLD, 2) == pytest.approx(dcg_2 / idcg_2)
