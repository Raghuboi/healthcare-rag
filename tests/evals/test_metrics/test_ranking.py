"""Hand-computed ranking metric formula tests (Plan 012)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evals.metrics.ranking import (
    GoldLabel,
    duplicate_evidence_rate,
    hit_at_k,
    macro_mean,
    missing_critical_evidence,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    rerank_delta,
)

# rank fixture: a=3, c=2, f=1 (f never retrieved)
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


def test_recall_no_gold_is_undefined() -> None:
    assert recall_at_k(RANKED, (), 5) is None
    assert recall_at_k((), (), 5) is None


def test_ndcg_does_not_reward_duplicate_or_equivalent_group_hits_twice() -> None:
    gold = (
        GoldLabel(chunk_ids=frozenset({"a", "a-equivalent"}), relevance=3),
        GoldLabel(chunk_ids=frozenset({"b"}), relevance=2),
    )
    assert ndcg_at_k(("a", "a", "a-equivalent", "b"), gold, 4) <= 1.0
    assert ndcg_at_k(("a", "a-equivalent", "b"), gold, 3) == pytest.approx(
        ndcg_at_k(("a", "x", "b"), gold, 3)
    )


@settings(max_examples=75, deadline=None)
@given(st.lists(st.sampled_from(("a", "a-equivalent", "b", "x")), max_size=20))
def test_ndcg_is_bounded_for_duplicate_rankings(ranked: list[str]) -> None:
    gold = (
        GoldLabel(chunk_ids=frozenset({"a", "a-equivalent"}), relevance=3),
        GoldLabel(chunk_ids=frozenset({"b"}), relevance=2),
    )
    assert 0.0 <= ndcg_at_k(ranked, gold, 10) <= 1.0


def test_precision_at_k() -> None:
    assert precision_at_k(RANKED, GOLD, 1) == pytest.approx(1.0)
    assert precision_at_k(RANKED, GOLD, 2) == pytest.approx(0.5)
    assert precision_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, GOLD, 5) == pytest.approx(0.4)
    assert precision_at_k(("x", "y"), GOLD, 5) == pytest.approx(0.0)
    assert precision_at_k((), GOLD, 5) == pytest.approx(0.0)


def test_reciprocal_rank_first_grade_2_or_more() -> None:
    assert reciprocal_rank(RANKED, GOLD) == pytest.approx(1.0)
    # grade-1 gold does not count for RR
    assert reciprocal_rank(("f", "x"), GOLD) == pytest.approx(0.0)
    assert reciprocal_rank(("x", "a"), GOLD) == pytest.approx(0.5)
    assert reciprocal_rank(("x", "y", "c"), GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank((), GOLD) == pytest.approx(0.0)
    assert reciprocal_rank(RANKED, ()) == pytest.approx(0.0)


def test_ndcg_at_k_hand_calculated() -> None:
    # grades at ranks 1..5: [3, 0, 2, 0, 0]; standard gain (2**grade - 1)
    dcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(4)
    # ideal DCG includes every gold grade in descending order (f:1 at rank 3)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert ndcg_at_k(RANKED, GOLD, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, GOLD, 10) == pytest.approx(dcg / idcg)
    # top-2 only sees the grade-3 hit; the ideal is truncated at k=2: [3, 2]
    dcg_2 = (2**3 - 1) / math.log2(2)
    idcg_2 = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert ndcg_at_k(RANKED, GOLD, 2) == pytest.approx(dcg_2 / idcg_2)


def test_ndcg_edge_cases() -> None:
    assert ndcg_at_k((), GOLD, 5) == pytest.approx(0.0)
    assert ndcg_at_k(RANKED, (), 5) == pytest.approx(0.0)
    # perfect ordering with equal gold grades -> 1.0
    perfect = GoldLabel(chunk_ids=frozenset({"a"}), relevance=3)
    assert ndcg_at_k(("a", "x"), (perfect,), 5) == pytest.approx(1.0)
    # every gold grade zero -> the ideal DCG is zero, so NDCG is undefined
    # and the metric reports 0.0 instead of dividing by zero.
    zero_gold = (
        GoldLabel(chunk_ids=frozenset({"a"}), relevance=0),
        GoldLabel(chunk_ids=frozenset({"b"}), relevance=0),
    )
    assert ndcg_at_k(RANKED, zero_gold, 5) == pytest.approx(0.0)


def test_duplicate_evidence_rate() -> None:
    assert duplicate_evidence_rate(("a", "a", "b")) == pytest.approx(1 / 3)
    assert duplicate_evidence_rate(("a", "b", "c")) == pytest.approx(0.0)
    assert duplicate_evidence_rate(()) == pytest.approx(0.0)
    assert duplicate_evidence_rate(("a", "a", "a")) == pytest.approx(2 / 3)


def test_missing_critical_evidence() -> None:
    critical = (GoldLabel(chunk_ids=frozenset({"a"}), relevance=3),)
    assert missing_critical_evidence(("x", "y", "z"), critical, 5) == 1
    assert missing_critical_evidence(("x", "a", "z"), critical, 5) == 0
    assert missing_critical_evidence(("x", "a", "z"), critical, 1) == 1
    assert missing_critical_evidence((), critical, 5) == 1
    assert missing_critical_evidence(RANKED, GOLD, 5) == 0  # a and c present
    # no critical gold labels -> nothing can be missing
    non_critical = (GoldLabel(chunk_ids=frozenset({"a"}), relevance=2),)
    assert missing_critical_evidence(("x",), non_critical, 5) == 0


def test_rerank_delta_identity_and_not_run() -> None:
    before = ("x", "a", "c")
    after = ("x", "a", "c")
    delta, applied = rerank_delta(before, after, GOLD, 5)
    assert applied is True
    assert delta == pytest.approx(0.0)
    # not-run semantics: after is None
    delta, applied = rerank_delta(before, None, GOLD, 5)
    assert applied is False
    assert delta is None


def test_macro_mean_ignores_undefined() -> None:
    assert macro_mean([0.5, 1.0, None]) == pytest.approx(0.75)
    assert macro_mean([None, None]) is None
    assert macro_mean([]) is None
    assert macro_mean([0.25]) == pytest.approx(0.25)
