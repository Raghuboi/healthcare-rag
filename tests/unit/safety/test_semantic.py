"""Semantic classifier model identity and protocol contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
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

    def classify(self, query: str) -> SemanticIntentDecision:
        return SemanticIntentDecision(intent=SemanticIntent.GENERAL, confidence=0.5)


def test_semantic_safety_classifier_protocol_accepts_a_noop_fake() -> None:
    assert isinstance(_DeterministicNoopClassifier(), SemanticSafetyClassifier)


def test_semantic_safety_classifier_protocol_rejects_non_conforming_object() -> None:
    class NotAClassifier:
        pass

    assert not isinstance(NotAClassifier(), SemanticSafetyClassifier)


def test_noop_classifier_returns_a_valid_decision() -> None:
    decision = _DeterministicNoopClassifier().classify("how should I store Lipitor?")
    assert decision.intent is SemanticIntent.GENERAL
    assert 0 <= decision.confidence <= 1
