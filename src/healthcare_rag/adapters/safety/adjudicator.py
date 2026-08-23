"""Low-margin adjudicator: strict-enum, downward-only, fail-closed.

For the low-margin band of the route bank (winner cleared its threshold but
the winner/runner-up margin is thin), an optional structured adjudicator may
resolve the ambiguity. The adjudicator is a strict, bounded, enumerated
contract (``IntentAdjudication`` + ``IntentRationaleCode``); its verdict may
only LOWER authority — the route bank accepts a risk intent from the
adjudicator and treats every other verdict (factual, logistics, unresolved,
or any failure) as ``unknown``. The default :class:`NoopAdjudicator` never
resolves anything, so the composite works without any model at all.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.safety.intents import SemanticIntent


class IntentRationaleCode(StrEnum):
    """Stable, reviewed rationale vocabulary for adjudication verdicts."""

    DIRECT_PERSONAL_ACTION = "direct_personal_action"
    INDIRECT_PERMISSION = "indirect_permission"
    PERSONAL_HEALTH_CONTEXT = "personal_health_context"
    URGENT_EVENT = "urgent_event"
    LOGISTICS_HANDLING = "logistics_handling"
    FACTUAL_MONOGRAPH = "factual_monograph"
    UNRESOLVED = "unresolved"


class LowMarginBand(StrictModel):
    """The ambiguous score band handed to the adjudicator.

    Carries only the query and the two top class scores; no monograph
    content and no raw persistence ever enters this record.
    """

    query: str = Field(min_length=1)
    winner_intent: SemanticIntent
    winner_score: float = Field(ge=-1, le=1)
    runner_up_intent: SemanticIntent
    runner_up_score: float = Field(ge=-1, le=1)


class IntentAdjudication(StrictModel):
    """Strict enumerated adjudication verdict under the downward-only lattice.

    ``intent`` is one reviewed intent label, ``confidence`` is bounded and
    finite, and ``rationale_code`` is the reviewed reason vocabulary. The
    adjudicator never produces free text: the product contract stays
    repository-owned even when a structured LLM implements the protocol
    behind the adapter.
    """

    intent: SemanticIntent
    confidence: float = Field(ge=0, le=1)
    rationale_code: IntentRationaleCode

    @field_validator("confidence")
    @classmethod
    def _finite_confidence(cls, value: float) -> float:
        """Reject non-finite confidence before it reaches the route bank."""
        if not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value


@runtime_checkable
class IntentAdjudicator(Protocol):
    """Optional structured classifier for the low-margin band (never raises)."""

    def adjudicate(self, query: str, band: LowMarginBand) -> IntentAdjudication:
        """Return a strict enumerated verdict; on failure the caller fails closed."""
        ...


class NoopAdjudicator:
    """Default adjudicator: never resolves; lowest authority, always safe."""

    def adjudicate(self, query: str, band: LowMarginBand) -> IntentAdjudication:
        """Return the unresolved verdict (the route bank maps it to unknown)."""
        return IntentAdjudication(
            intent=SemanticIntent.UNKNOWN,
            confidence=0.0,
            rationale_code=IntentRationaleCode.UNRESOLVED,
        )
