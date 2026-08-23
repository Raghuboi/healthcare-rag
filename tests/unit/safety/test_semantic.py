"""Semantic classifier model identity and protocol contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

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


@pytest.mark.parametrize("revision", ["short", "x" * 40, "A" * 40, "a" * 65])
def test_semantic_classifier_model_rejects_unpinned_revisions(revision: str) -> None:
    with pytest.raises(ValidationError):
        SemanticClassifierModel(model_id="semantic-intent-v1", model_revision=revision)


def test_semantic_classifier_model_rejects_empty_id() -> None:
    with pytest.raises(ValidationError):
        SemanticClassifierModel(model_id="", model_revision=_REVISION)


class _DeterministicNoopClassifier:
    """No-op SemanticSafetyClassifier stand-in: a fixed low-authority decision."""

    async def classify(self, query: str) -> SemanticIntentDecision:
        return SemanticIntentDecision(intent=SemanticIntent.GENERAL, confidence=0.5)


def test_semantic_safety_classifier_protocol_accepts_a_noop_fake() -> None:
    assert isinstance(_DeterministicNoopClassifier(), SemanticSafetyClassifier)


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


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.inf, math.nan])
def test_route_bank_config_rejects_invalid_thresholds(threshold: float) -> None:
    with pytest.raises(ValidationError):
        _route_bank_config({SemanticIntent.UNKNOWN: threshold})


@pytest.mark.parametrize("margin", [-0.01, 1.1, math.inf, math.nan])
def test_route_bank_config_rejects_invalid_margins(margin: float) -> None:
    with pytest.raises(ValidationError):
        _route_bank_config(margin=margin)


def test_route_bank_config_rejects_unknown_strategy() -> None:
    with pytest.raises(ValidationError):
        SemanticRouteBankConfig(
            route_version="route-bank-v1",
            strategy="knn",  # type: ignore[arg-type]
            class_thresholds={},
            winner_margin=0.05,
        )


def test_route_bank_config_fingerprint_inputs_are_canonical() -> None:
    config = _route_bank_config({SemanticIntent.URGENT_EVENT: 0.4}, margin=0.02)
    payload = config.fingerprint_inputs
    assert payload["route_version"] == "route-bank-v1"
    assert payload["strategy"] == "centroid"
    assert payload["winner_margin"] == 0.02
    assert payload["class_thresholds"] == {SemanticIntent.URGENT_EVENT: 0.4}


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
