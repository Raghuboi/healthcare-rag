"""Semantic intent vocabulary and decision value contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision


def test_semantic_intent_vocabulary_is_stable() -> None:
    assert [item.value for item in SemanticIntent] == [
        "product_information",
        "adverse_reactions",
        "dosage_administration",
        "drug_interactions",
        "storage_handling",
        "overdose_information",
        "general",
        "urgent_event",
        "personal_medication_action",
        "personal_health_interpretation",
        "treatment_selection",
        "factual_monograph_question",
        "source_framed_fact",
        "logistics_or_handling",
        "unknown",
    ]


def test_semantic_intent_decision_accepts_valid_values() -> None:
    decision = SemanticIntentDecision(intent=SemanticIntent.ADVERSE_REACTIONS, confidence=0.87)
    assert decision.intent is SemanticIntent.ADVERSE_REACTIONS
    assert decision.confidence == 0.87


@pytest.mark.parametrize("confidence", [-0.01, math.nan])
def test_semantic_intent_decision_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValidationError):
        SemanticIntentDecision(intent=SemanticIntent.GENERAL, confidence=confidence)
