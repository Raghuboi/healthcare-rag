"""Reranking score application and reranker protocol contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.reranking import (
    RerankClient,
    RerankScore,
    RerankStage,
    apply_rerank_scores,
    blend_rerank_scores,
    enforce_top_rank_protection,
    exact_hit_tokens,
    normalize_rerank_scores,
    position_prior,
    significant_query_tokens,
)


def _evidence(
    evidence_id: str,
    score: float = 0.0,
    text: str = "Synthetic monograph text.",
    section: str | None = "storage",
    page: int = 3,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="r" * 16,
        page_numbers=(page,),
        section=section,
        text=text,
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


# ---------------------------------------------------------------------------
# Query-local score normalization
# ---------------------------------------------------------------------------


def test_normalize_rerank_scores_maps_to_unit_interval_preserving_order() -> None:
    assert normalize_rerank_scores((1.0, 2.0, 3.0, 4.0)) == (0.0, 1 / 3, 2 / 3, 1.0)
    assert normalize_rerank_scores((4.0, 2.0, 3.0, 1.0)) == (1.0, 1 / 3, 2 / 3, 0.0)


def test_normalize_rerank_scores_preserves_ties_and_empty_input() -> None:
    assert normalize_rerank_scores((1.0, 1.0, 2.0)) == (0.0, 0.0, 1.0)
    assert normalize_rerank_scores(()) == ()


def test_normalize_rerank_scores_degenerate_set_maps_to_midpoint() -> None:
    assert normalize_rerank_scores((3.0, 3.0, 3.0)) == (0.5, 0.5, 0.5)


def test_normalize_rerank_scores_rejects_non_finite() -> None:
    for bad in (math.inf, math.nan):
        with pytest.raises(ValueError, match="finite"):
            normalize_rerank_scores((1.0, bad))


# ---------------------------------------------------------------------------
# Position-aware blend
# ---------------------------------------------------------------------------


def test_position_prior_is_linear_over_the_bounded_input() -> None:
    assert position_prior(1, 4) == 1.0
    assert position_prior(2, 4) == 0.75
    assert position_prior(3, 4) == 0.5
    assert position_prior(4, 4) == 0.25
    with pytest.raises(ValueError, match="source_rank"):
        position_prior(0, 4)
    with pytest.raises(ValueError, match="source_rank"):
        position_prior(5, 4)
    with pytest.raises(ValueError, match="depth"):
        position_prior(1, 0)


def test_blend_rerank_scores_mixes_learned_score_and_position_prior() -> None:
    # Learned scores favor the second candidate, the prior favors the first.
    blended = blend_rerank_scores(
        normalized_rerank=(0.0, 1.0),
        source_rank=(1, 2),
        blend_weight=0.5,
        depth=2,
    )
    assert blended == pytest.approx((0.5, 0.75))
    # Weight zero is the pure prior; weight one is the pure learned order.
    pure_prior = blend_rerank_scores(
        normalized_rerank=(1.0, 0.0),
        source_rank=(1, 2),
        blend_weight=0.0,
        depth=2,
    )
    assert pure_prior == pytest.approx((1.0, 0.5))
    pure_learned = blend_rerank_scores(
        normalized_rerank=(0.0, 1.0),
        source_rank=(1, 2),
        blend_weight=1.0,
        depth=2,
    )
    assert pure_learned == pytest.approx((0.0, 1.0))


def test_blend_rerank_scores_validates_inputs() -> None:
    with pytest.raises(ValueError, match="blend_weight"):
        blend_rerank_scores(normalized_rerank=(0.0,), source_rank=(1,), blend_weight=1.5, depth=1)
    with pytest.raises(ValueError, match="agree"):
        blend_rerank_scores(normalized_rerank=(0.0,), source_rank=(1, 2), blend_weight=0.5, depth=2)
    with pytest.raises(ValueError, match="finite"):
        blend_rerank_scores(
            normalized_rerank=(math.inf,), source_rank=(1,), blend_weight=0.5, depth=1
        )


# ---------------------------------------------------------------------------
# Exact-hit detection and top-rank protection
# ---------------------------------------------------------------------------


def test_significant_query_tokens_filters_short_tokens() -> None:
    assert significant_query_tokens("how is it stored") == frozenset({"how", "stored"})
    assert significant_query_tokens("at") == frozenset()


def test_exact_hit_tokens_requires_full_significant_coverage() -> None:
    text = "Store at room temperature between 68 and 77 degrees."
    assert exact_hit_tokens("store room temperature", text)
    assert not exact_hit_tokens("store cold temperature", text)
    assert not exact_hit_tokens("at", text)  # no significant tokens to cover
    with pytest.raises(ValueError, match="positive"):
        exact_hit_tokens("store", text, min_tokens=0)


def test_enforce_top_rank_protection_moves_protected_up_to_the_floor() -> None:
    ordered = tuple(_evidence(f"evidence-000{i}") for i in range(1, 6))
    protected = frozenset({"evidence-0005"})
    output = enforce_top_rank_protection(ordered, protected, floor=3)
    assert [item.evidence_id for item in output] == [
        "evidence-0001",
        "evidence-0002",
        "evidence-0005",
        "evidence-0003",
        "evidence-0004",
    ]
    # Identity is preserved: a permutation of the input.
    assert {item.evidence_id for item in output} == {item.evidence_id for item in ordered}


def test_enforce_top_rank_protection_leaves_in_window_candidates_untouched() -> None:
    ordered = tuple(_evidence(f"evidence-000{i}") for i in range(1, 6))
    protected = frozenset({"evidence-0002", "evidence-0004"})
    assert enforce_top_rank_protection(ordered, protected, floor=4) == ordered


def test_enforce_top_rank_protection_is_deterministic_and_validates() -> None:
    ordered = tuple(_evidence(f"evidence-000{i}") for i in range(1, 6))
    protected = frozenset({"evidence-0005"})
    first = enforce_top_rank_protection(ordered, protected, floor=3)
    second = enforce_top_rank_protection(ordered, protected, floor=3)
    assert first == second
    with pytest.raises(ValueError, match="floor"):
        enforce_top_rank_protection(ordered, protected, floor=0)
    with pytest.raises(ValueError, match="must exist"):
        enforce_top_rank_protection(ordered, frozenset({"evidence-9999"}), floor=3)
    assert enforce_top_rank_protection(ordered, frozenset(), floor=3) == ordered


# ---------------------------------------------------------------------------
# RerankStage composition
# ---------------------------------------------------------------------------


class _FakeRetriever:
    """Inner retriever stand-in returning a fixed evidence list."""

    def __init__(self, items: tuple[Evidence, ...]) -> None:
        self.items = items
        self.calls = 0

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        self.calls += 1
        return self.items


class _FakeRerankClient:
    """RerankClient stand-in returning one canned score per input text."""

    def __init__(self, scores: tuple[float, ...] | None = None) -> None:
        self.scores = scores
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        self.calls.append((query, texts))
        if self.scores is None:
            raise RetrievalUnavailable("injected reranker failure")
        if len(self.scores) != len(texts):
            raise AssertionError("fake score count mismatch")
        return self.scores


class _ExplodingRerankClient:
    """Client that fails if ever called (for short-circuit tests)."""

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        raise AssertionError("rerank must not be called")


def _stage(
    items: tuple[Evidence, ...],
    scores: tuple[float, ...] | None,
    *,
    rerank_depth: int = 8,
    final_depth: int = 4,
    blend_weight: float = 0.6,
    top_rank_protection: bool = True,
    min_exact_tokens: int = 1,
    max_per_section: int = 2,
    max_per_page: int = 2,
    preserve_top_n: int = 1,
) -> RerankStage:
    return RerankStage(
        _FakeRetriever(items),
        _FakeRerankClient(scores),
        rerank_depth=rerank_depth,
        final_depth=final_depth,
        blend_weight=blend_weight,
        top_rank_protection=top_rank_protection,
        min_exact_tokens=min_exact_tokens,
        max_per_section=max_per_section,
        max_per_page=max_per_page,
        preserve_top_n=preserve_top_n,
    )


@pytest.mark.asyncio
async def test_stage_reranks_prefix_with_identity_trace() -> None:
    items = (
        _evidence("evidence-0001", text="First storage sentence.", section="s1", page=1),
        _evidence("evidence-0002", text="Second storage sentence.", section="s2", page=2),
        _evidence("evidence-0003", text="Third storage sentence.", section="s3", page=3),
        _evidence("evidence-0004", text="Fourth storage sentence.", section="s4", page=4),
        _evidence("evidence-0005", text="Fifth storage sentence.", section="s5", page=5),
    )
    stage = _stage(items, (0.1, 0.9, 0.5, 0.4, 0.2), blend_weight=1.0)
    output = await stage.retrieve("storage", (Product.LIPITOR,))
    # Pure learned order leads with the second candidate; the pre-rerank top
    # hit is an exact query-token match ("storage" appears in its text), so
    # top-rank protection keeps it inside the cited window at the floor.
    assert [item.evidence_id for item in output] == [
        "evidence-0002",
        "evidence-0003",
        "evidence-0004",
        "evidence-0001",
    ]
    trace = stage.rerank_observation()
    assert trace is not None
    before, after = trace
    assert set(after) == set(before)
    assert len(after) == len(before)


@pytest.mark.asyncio
async def test_stage_never_demotes_exact_top_hit_below_citation_floor() -> None:
    top_text = "Storage at room temperature is recommended for this product."
    items = (
        _evidence("evidence-0001", text=top_text),
        _evidence("evidence-0002", text="A different unrelated statement here."),
        _evidence("evidence-0003", text="Another unrelated statement here."),
        _evidence("evidence-0004", text="Yet another unrelated statement here."),
        _evidence("evidence-0005", text="A final unrelated statement here."),
    )
    # The learned scores rank the exact top hit last.
    stage = _stage(items, (0.0, 1.0, 0.9, 0.8, 0.7), blend_weight=1.0)
    output = await stage.retrieve("storage room temperature", (Product.LIPITOR,))
    ids = [item.evidence_id for item in output]
    assert "evidence-0001" in ids
    assert ids.index("evidence-0001") < 4  # never below the citation floor


@pytest.mark.asyncio
async def test_stage_demotes_non_exact_top_hit_without_protection() -> None:
    items = (
        _evidence("evidence-0001", text="Completely different content here."),
        _evidence("evidence-0002", text="Storage at room temperature is recommended."),
    )
    stage = _stage(items, (0.0, 1.0), blend_weight=1.0)
    output = await stage.retrieve("storage room temperature", (Product.LIPITOR,))
    assert [item.evidence_id for item in output] == ["evidence-0002", "evidence-0001"]


@pytest.mark.asyncio
async def test_stage_short_circuits_single_candidate_without_client_call() -> None:
    items = (_evidence("evidence-0001"),)
    stage = RerankStage(
        _FakeRetriever(items),
        _ExplodingRerankClient(),
        rerank_depth=4,
        final_depth=2,
    )
    output = await stage.retrieve("storage", (Product.LIPITOR,))
    assert [item.evidence_id for item in output] == ["evidence-0001"]
    trace = stage.rerank_observation()
    assert trace is not None
    before, after = trace
    assert before == ("evidence-0001",)
    assert after == ("evidence-0001",)


@pytest.mark.asyncio
async def test_stage_propagates_client_failure_without_silent_fallback() -> None:
    items = tuple(_evidence(f"evidence-000{i}") for i in range(1, 4))
    stage = _stage(items, None)  # client raises RetrievalUnavailable
    with pytest.raises(RetrievalUnavailable):
        await stage.retrieve("storage", (Product.LIPITOR,))
    # The trace still records the attempted rerank for diagnostics.
    trace = stage.rerank_observation()
    assert trace is not None
    before, after = trace
    assert before is not None and after == before


@pytest.mark.asyncio
async def test_stage_diversity_deduplicates_and_caps_sections() -> None:
    same_text = "Storage at room temperature."
    items = (
        _evidence("evidence-0001", text=same_text),
        _evidence("evidence-0002", text=same_text),
        _evidence("evidence-0003", text="A different storage statement."),
        _evidence("evidence-0004", text="Another different storage statement."),
        _evidence("evidence-0005", text="A final different storage statement."),
    )
    stage = _stage(items, (1.0, 0.9, 0.8, 0.7, 0.6), blend_weight=1.0)
    output = await stage.retrieve("storage", (Product.LIPITOR,))
    ids = [item.evidence_id for item in output]
    assert len(ids) == len(set(ids))
    assert "evidence-0002" not in ids  # content-hash duplicate of the top hit
    assert len(ids) <= 4  # final_depth bound


@pytest.mark.asyncio
async def test_stage_is_deterministic_across_repeated_runs() -> None:
    items = tuple(_evidence(f"evidence-000{i}") for i in range(1, 6))
    scores = (0.1, 0.9, 0.5, 0.4, 0.2)
    first = await _stage(items, scores, blend_weight=1.0).retrieve("storage", (Product.LIPITOR,))
    second = await _stage(items, scores, blend_weight=1.0).retrieve("storage", (Product.LIPITOR,))
    assert first == second


def test_stage_validates_constructor_contract() -> None:
    items = (_evidence("evidence-0001"),)
    with pytest.raises(ValueError, match="final_depth"):
        RerankStage(_FakeRetriever(items), _ExplodingRerankClient(), rerank_depth=2, final_depth=3)
    with pytest.raises(ValueError, match="blend_weight"):
        RerankStage(
            _FakeRetriever(items),
            _ExplodingRerankClient(),
            rerank_depth=2,
            final_depth=1,
            blend_weight=1.5,
        )
    with pytest.raises(ValueError, match="preserve_top_n"):
        RerankStage(
            _FakeRetriever(items),
            _ExplodingRerankClient(),
            rerank_depth=2,
            final_depth=1,
            preserve_top_n=2,
        )


@pytest.mark.asyncio
async def test_stage_observation_is_none_before_any_retrieval() -> None:
    stage = _stage((_evidence("evidence-0001"),), (1.0,))
    assert stage.rerank_observation() is None
