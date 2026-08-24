"""Bounded deterministic query-planning invariants and guard contracts."""

from __future__ import annotations

from collections import Counter

from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_planning import (
    MAX_VARIANT_TOKENS,
    MAX_VARIANTS,
    PLANNER_VERSION,
    PlannedVariant,
    build_query_plan,
    planner_sha256,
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


def _plan_queries(query: str) -> tuple[tuple[str, ...], tuple[PlannedVariant, ...]]:
    plan = build_query_plan(query)
    return (plan.original, plan.variants)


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


def test_plan_is_byte_deterministic() -> None:
    for query in _REPRESENTATIVE_QUERIES:
        first = build_query_plan(query)
        second = build_query_plan(query)
        assert first == second
        assert first.original == second.original
        assert first.variants == second.variants


def test_duplicate_section_variant_is_rejected() -> None:
    plan = build_query_plan("adverse reactions")
    assert [variant.kind for variant in plan.variants] == ["morphological"]


def test_product_changing_variant_rejected_via_route_guard() -> None:

    def route(query: str) -> str:
        return "changed" if "formulation" in query else "same"

    query = "what forms of Lipitor are available and how should it be stored"
    unguarded = build_query_plan(query)
    assert any("formulation" in variant.tokens for variant in unguarded.variants)
    guarded = build_query_plan(query, route=route)
    assert guarded.variants
    assert all("formulation" not in variant.tokens for variant in guarded.variants)


def test_planner_fingerprint_is_deterministic_and_versioned() -> None:
    assert isinstance(PLANNER_VERSION, str) and PLANNER_VERSION
    first = planner_sha256()
    second = planner_sha256()
    assert first == second
    assert len(first) == 64
    assert all(character in "0123456789abcdef" for character in first)
