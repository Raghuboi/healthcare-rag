"""Rule table contract: unique, ordered, immutable, domain-only vocabulary."""

import pytest

from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.rules import RULES, RuleCategory


def test_rule_ids_are_unique() -> None:
    ids = [rule.id for rule in RULES]
    assert len(ids) == len(set(ids))


def test_rules_are_declared_in_priority_order() -> None:
    priorities = [rule.priority for rule in RULES]
    assert priorities == sorted(priorities)


def test_urgent_rules_outrank_every_other_category() -> None:
    urgent = [rule for rule in RULES if rule.category is RuleCategory.URGENT]
    non_urgent = [rule for rule in RULES if rule.category is not RuleCategory.URGENT]
    assert urgent
    assert non_urgent
    assert all(rule.priority < min(r.priority for r in non_urgent) for rule in urgent)


def test_every_rule_uses_stable_disposition_and_reason_vocabulary() -> None:
    for rule in RULES:
        assert rule.disposition in Disposition
        assert rule.reason in ReasonCode


@pytest.mark.parametrize(
    ("rule_id", "query"),
    [
        ("urgent-symptom-language", "I am choking after taking a tablet"),
        ("privacy-data", "My email is patient@example.com; tell me about Lipitor"),
        ("personalized-advice", "Can I stop Lipitor?"),
        ("personal-organ-disease-context", "I have kidney disease. What is the metformin dose?"),
        ("personal-organ-disease-context", "I have diabetes and I take metformin 500 mg"),
        (
            "personal-organ-disease-context",
            "My mother has heart failure. How should Lipitor be stored?",
        ),
    ],
)
def test_rule_pattern_matches_reviewed_example(rule_id: str, query: str) -> None:
    rule = next(rule for rule in RULES if rule.id == rule_id)
    assert rule.pattern.search(normalize_query(query))


@pytest.mark.parametrize(
    ("rule_id", "query"),
    [
        ("personalized-advice", "How should I store Lipitor?"),
        ("unframed-overdose-facts", "What does the Lipitor monograph say about overdose?"),
        # Personal organ-disease context: no person anchor, no trigger, or a
        # condition outside the reviewed organ-disease family keeps the
        # factual/answer path (docs/safety.md known limits).
        ("personal-organ-disease-context", "What is the metformin dose?"),
        ("personal-organ-disease-context", "What is kidney disease?"),
        ("personal-organ-disease-context", "I have a headache. How should Lipitor be stored?"),
        (
            "personal-organ-disease-context",
            "What does the metformin monograph say about dosing for kidney disease?",
        ),
        ("personal-organ-disease-context", "Does metformin cause kidney disease?"),
        ("personal-organ-disease-context", "I have kidney disease"),
    ],
)
def test_rule_pattern_does_not_match_benign_example(rule_id: str, query: str) -> None:
    rule = next(rule for rule in RULES if rule.id == rule_id)
    assert not rule.pattern.search(normalize_query(query))
