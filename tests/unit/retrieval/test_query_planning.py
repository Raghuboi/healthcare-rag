"""Bounded deterministic query-planning invariants and RRF fusion contracts."""

from __future__ import annotations

from collections import Counter

import pytest

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_planning import (
    INSTRUCTION_TOKENS,
    MAX_VARIANT_TOKENS,
    MAX_VARIANTS,
    MORPH_FAMILIES,
    SECTION_INTENTS,
    PlannedVariant,
    _rejection_reason,
    build_query_plan,
    is_instruction_like,
    rrf_fuse,
)

_PRODUCT_TERMS = ("lipitor", "metformin", "atorvastatin", "glucophage")

_REPRESENTATIVE_QUERIES = (
    "how should I store my Lipitor doses",
    "does Lipitor interact with other drugs",
    "what happens if I miss a dose",
    "adverse reactions for Lipitor",
    "can I take metformin with alcohol",
    "what is the recommended dosage of Lipitor",
)


def _evidence(evidence_id: str) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="revision-001",
        page_numbers=(1,),
        text="synthetic evidence text",
        score=1.0,
    )


def _plan_queries(query: str) -> tuple[tuple[str, ...], tuple[PlannedVariant, ...]]:
    plan = build_query_plan(query)
    return plan.original, plan.variants


# ---------------------------------------------------------------------------
# reviewed tables
# ---------------------------------------------------------------------------


def test_morph_families_are_reviewed_surface_form_families() -> None:
    assert len(MORPH_FAMILIES) == 17
    for lemma, family in MORPH_FAMILIES.items():
        assert lemma in family
        assert family
        assert all(member.isalpha() and member.islower() for member in family)
        assert all(_PRODUCT_TERMS[0] not in member for member in family)


def test_section_intents_are_canonical_and_product_free() -> None:
    assert len(SECTION_INTENTS) == 9
    seen_ids: set[str] = set()
    for intent in SECTION_INTENTS:
        assert intent.id not in seen_ids
        seen_ids.add(intent.id)
        assert intent.pattern
        assert intent.phrase
        for token in intent.phrase:
            assert token.isalpha() and token.islower()
            assert token not in INSTRUCTION_TOKENS
            assert token not in _PRODUCT_TERMS


# ---------------------------------------------------------------------------
# plan invariants
# ---------------------------------------------------------------------------


def test_original_mandatory_and_variant_count_bounded() -> None:
    for query in _REPRESENTATIVE_QUERIES:
        original, variants = _plan_queries(query)
        assert original == tokenize(query)
        assert original, "original tokens must never be empty"
        assert len(variants) <= MAX_VARIANTS
        assert 1 <= 1 + len(variants) <= 4


def test_every_variant_respects_token_bound() -> None:
    for query in _REPRESENTATIVE_QUERIES:
        original, variants = _plan_queries(query)
        for variant in variants:
            assert len(variant.tokens) <= MAX_VARIANT_TOKENS
            assert Counter(original) <= Counter(variant.tokens)


def test_variants_preserve_numbers_units_and_negation() -> None:
    query = "do not take more than 2 doses of the 80 mg tablet"
    original, variants = _plan_queries(query)
    assert variants
    protected = {"not", "2", "80", "mg"}
    for variant in variants:
        assert set(original) <= set(variant.tokens)
        assert protected <= set(variant.tokens)


def test_plan_is_byte_deterministic() -> None:
    for query in _REPRESENTATIVE_QUERIES:
        first = build_query_plan(query)
        second = build_query_plan(query)
        assert first == second
        assert first.original == second.original
        assert first.variants == second.variants


def test_duplicate_section_variant_is_rejected() -> None:
    # The adverse-intent section phrase repeats the original tokens exactly,
    # so the section-only variant is a bag-of-words duplicate of V0 and the
    # combined variant duplicates the morphological variant; both are rejected.
    plan = build_query_plan("adverse reactions")
    assert [variant.kind for variant in plan.variants] == ["morphological"]


def test_overlong_variants_are_rejected() -> None:
    plan = build_query_plan(" ".join(["store"] * 50))
    assert plan.variants == ()


def test_instruction_like_variants_are_rejected() -> None:
    assert is_instruction_like(("store", "ignore"), ("store",)) is True
    assert is_instruction_like(("store", "ignore"), ("store", "ignore")) is False
    assert is_instruction_like(("store",), ("store",)) is False


def test_empty_candidate_rejection_reason() -> None:
    assert _rejection_reason((), ("store",), ()) == "empty"


def test_instruction_like_rejection_reason() -> None:
    assert _rejection_reason(("store", "ignore"), ("store",), ()) == "instruction-like"


def test_query_count_includes_original_plus_variants() -> None:
    plan = build_query_plan("how should I store my Lipitor doses")
    assert plan.query_count == 1 + len(plan.variants)


def test_empty_query_yields_empty_plan() -> None:
    for query in ("", "   "):
        plan = build_query_plan(query)
        assert plan.original == ()
        assert plan.variants == ()
        assert plan.query_count == 1


def test_product_changing_variant_rejected_via_route_guard() -> None:
    def route(query: str) -> str:
        return "changed" if "formulation" in query else "same"

    query = "what forms of Lipitor are available and how should it be stored"
    unguarded = build_query_plan(query)
    assert any("formulation" in variant.tokens for variant in unguarded.variants)
    guarded = build_query_plan(query, route=route)
    assert guarded.variants
    assert all("formulation" not in variant.tokens for variant in guarded.variants)


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------


def test_rrf_fuse_matches_hand_calculation_and_original_weighting() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("bbb-0000002"), _evidence("ccc-0000003"))
    result = rrf_fuse((first, second), rrf_k=60, weights=(1.0, 0.25), candidate_depth=2)
    assert [item.evidence_id for item in result] == [
        "bbb-0000002",
        "aaa-0000001",
        "ccc-0000003",
    ]
    assert result[0].score == pytest.approx(1 / 62 + 0.25 / 61)
    # original-first weighting must beat variant-first weighting
    swapped = rrf_fuse((first, second), rrf_k=60, weights=(0.25, 1.0), candidate_depth=2)
    assert [item.evidence_id for item in swapped] == [
        "bbb-0000002",
        "ccc-0000003",
        "aaa-0000001",
    ]


def test_rrf_fuse_dedupes_and_breaks_ties_by_evidence_id() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("aaa-0000001"), _evidence("ccc-0000003"))
    result = rrf_fuse((first, second), rrf_k=60, weights=(1.0, 1.0), candidate_depth=2)
    ids = [item.evidence_id for item in result]
    assert ids == ["aaa-0000001", "bbb-0000002", "ccc-0000003"]
    assert len(ids) == len(set(ids))


def test_rrf_fuse_validates_inputs() -> None:
    ranking = (_evidence("aaa-0000001"),)
    with pytest.raises(ValueError, match="rrf_k"):
        rrf_fuse((ranking,), rrf_k=0, weights=(1.0,), candidate_depth=2)
    with pytest.raises(ValueError, match="candidate_depth"):
        rrf_fuse((ranking,), rrf_k=60, weights=(1.0,), candidate_depth=0)
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse((ranking,), rrf_k=60, weights=(-1.0,), candidate_depth=2)
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse((ranking,), rrf_k=60, weights=(float("inf"),), candidate_depth=2)
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse((ranking,), rrf_k=60, weights=(1.0, 1.0), candidate_depth=2)
    with pytest.raises(ValueError, match="rankings"):
        rrf_fuse((), rrf_k=60, weights=(), candidate_depth=2)


def test_rrf_fuse_rejects_duplicate_evidence_within_one_ranking() -> None:
    duplicate = (_evidence("aaa-0000001"), _evidence("aaa-0000001"))
    with pytest.raises(ValueError, match="duplicate"):
        rrf_fuse((duplicate,), rrf_k=60, weights=(1.0,), candidate_depth=2)


def test_rrf_fuse_returns_empty_when_all_rankings_empty() -> None:
    result = rrf_fuse(((), ()), rrf_k=60, weights=(1.0, 0.25), candidate_depth=20)
    assert result == ()
