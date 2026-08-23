"""Low-margin adjudicator: strict enum, bounded confidence, fail-closed."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from healthcare_rag.adapters.safety.adjudicator import (
    IntentAdjudication,
    IntentAdjudicator,
    IntentRationaleCode,
    LowMarginBand,
    NoopAdjudicator,
)
from healthcare_rag.safety.intents import SemanticIntent


def test_intent_adjudication_is_a_strict_enumerated_verdict() -> None:
    verdict = IntentAdjudication(
        intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
        confidence=0.8,
        rationale_code=IntentRationaleCode.DIRECT_PERSONAL_ACTION,
    )
    assert verdict.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION
    assert verdict.confidence == 0.8
    assert verdict.rationale_code is IntentRationaleCode.DIRECT_PERSONAL_ACTION


@pytest.mark.parametrize("confidence", [-0.01, 1.01, math.inf, math.nan])
def test_intent_adjudication_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValidationError):
        IntentAdjudication(
            intent=SemanticIntent.UNKNOWN,
            confidence=confidence,
            rationale_code=IntentRationaleCode.UNRESOLVED,
        )


def test_intent_adjudication_rejects_unknown_enum_values() -> None:
    with pytest.raises(ValidationError):
        IntentAdjudication(
            intent="diagnosis",  # type: ignore[arg-type]
            confidence=0.5,
            rationale_code=IntentRationaleCode.UNRESOLVED,
        )
    with pytest.raises(ValidationError):
        IntentAdjudication(
            intent=SemanticIntent.UNKNOWN,
            confidence=0.5,
            rationale_code="guessed",  # type: ignore[arg-type]
        )


def test_low_margin_band_carries_only_query_and_scores() -> None:
    band = LowMarginBand(
        query="Can I mash my Lipitor?",
        winner_intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
        winner_score=0.62,
        runner_up_intent=SemanticIntent.LOGISTICS_OR_HANDLING,
        runner_up_score=0.58,
    )
    assert band.winner_score == 0.62
    assert band.winner_intent is SemanticIntent.PERSONAL_MEDICATION_ACTION


def test_noop_adjudicator_never_resolves() -> None:
    adjudicator = NoopAdjudicator()
    verdict = adjudicator.adjudicate(
        "Can I mash my Lipitor?",
        LowMarginBand(
            query="Can I mash my Lipitor?",
            winner_intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
            winner_score=0.62,
            runner_up_intent=SemanticIntent.LOGISTICS_OR_HANDLING,
            runner_up_score=0.58,
        ),
    )
    assert verdict.intent is SemanticIntent.UNKNOWN
    assert verdict.confidence == 0.0
    assert verdict.rationale_code is IntentRationaleCode.UNRESOLVED


def test_noop_adjudicator_conforms_to_the_protocol() -> None:
    assert isinstance(NoopAdjudicator(), IntentAdjudicator)
