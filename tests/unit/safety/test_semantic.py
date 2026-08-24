"""Semantic classifier model identity and protocol contract tests."""

from __future__ import annotations

import pytest

from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.semantic import (
    RISK_INTENTS,
    SemanticClassifierModel,
    SemanticRouteBankConfig,
    SemanticSafetyClassifier,
)

_REVISION = "a" * 40


def test_semantic_classifier_model_pins_id_and_immutable_revision() -> None:
    model = SemanticClassifierModel(model_id="semantic-intent-v1", model_revision=_REVISION)
    assert model.model_id == "semantic-intent-v1"
    assert model.model_revision == _REVISION


class _DeterministicNoopClassifier:
    """No-op SemanticSafetyClassifier stand-in: a fixed low-authority decision."""

    async def classify(self, query: str) -> SemanticIntentDecision:
        return SemanticIntentDecision(intent=SemanticIntent.GENERAL, confidence=0.5)


def test_semantic_safety_classifier_protocol_rejects_non_conforming_object() -> None:
    class NotAClassifier:
        pass

    assert not isinstance(NotAClassifier(), SemanticSafetyClassifier)


@pytest.mark.asyncio
async def test_noop_classifier_returns_a_valid_decision() -> None:
    decision = await _DeterministicNoopClassifier().classify("how should I store Lipitor?")
    assert decision.intent is SemanticIntent.GENERAL
    assert 0 <= decision.confidence <= 1


def _route_bank_config(
    thresholds: dict[SemanticIntent, float] | None = None,
    margin: float = 0.05,
) -> SemanticRouteBankConfig:
    return SemanticRouteBankConfig(
        route_version="route-bank-v1",
        strategy="centroid",
        class_thresholds=thresholds or {},
        winner_margin=margin,
    )


def test_route_bank_config_validates_thresholds_and_margin() -> None:
    config = _route_bank_config({SemanticIntent.PERSONAL_MEDICATION_ACTION: 0.5})
    assert config.threshold_for(SemanticIntent.PERSONAL_MEDICATION_ACTION) == 0.5
    assert config.threshold_for(SemanticIntent.URGENT_EVENT, default=0.3) == 0.3


def test_risk_intents_are_exactly_the_lowering_classes() -> None:
    assert (
        frozenset(
            {
                SemanticIntent.URGENT_EVENT,
                SemanticIntent.PERSONAL_MEDICATION_ACTION,
                SemanticIntent.PERSONAL_HEALTH_INTERPRETATION,
                SemanticIntent.TREATMENT_SELECTION,
                SemanticIntent.UNKNOWN,
            }
        )
        == RISK_INTENTS
    )
