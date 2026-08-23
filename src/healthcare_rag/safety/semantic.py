"""Semantic safety classifier contract: non-blocking, pinned, fail-closed.

``SemanticSafetyClassifier`` is the internal async protocol for the semantic
intent stage of the composite safety policy. It sits below the application
ports and below the deterministic rules: the classifier is invoked only
after the deterministic high-authority rules have passed, its decision is
constrained by the downward-only lattice (it can only restrict, never
promote), and it is never the blocking authority for any disposition. The
boundary is asynchronous (decision 02-authority-and-failure) because the
semantic stage may call a local model or service; the deterministic
evaluator remains a pure synchronous component used by the composite.
"""

from __future__ import annotations

import math
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision

REVISION_PATTERN = r"^[0-9a-f]{40,64}$"

#: Intent classes the composite policy may lower a deterministic answer to.
#: Everything else in :class:`SemanticIntent` keeps the deterministic answer.
RISK_INTENTS: frozenset[SemanticIntent] = frozenset(
    {
        SemanticIntent.URGENT_EVENT,
        SemanticIntent.PERSONAL_MEDICATION_ACTION,
        SemanticIntent.PERSONAL_HEALTH_INTERPRETATION,
        SemanticIntent.TREATMENT_SELECTION,
        SemanticIntent.UNKNOWN,
    }
)


class SemanticRouteBankConfig(StrictModel):
    """Pinned, fingerprinted configuration for the embedding route bank.

    Records every material option of the centroid/exemplar route bank: the
    strategy, per-class similarity thresholds, the winner/runner-up margin
    that opens the low-margin band, and the route version. The pinned model
    identity and the example IDs/hashes live with the route-example dataset;
    the adapter fingerprints the whole reviewed configuration (model + route
    version + thresholds + margin + example IDs/hashes) so any change is
    visible.
    """

    route_version: str = Field(min_length=1, max_length=64)
    strategy: Literal["centroid", "exemplar"] = "centroid"
    class_thresholds: dict[SemanticIntent, float] = Field(default_factory=dict)
    winner_margin: float = Field(default=0.0, ge=0, le=1)

    @field_validator("class_thresholds")
    @classmethod
    def _finite_bounded_thresholds(
        cls, value: dict[SemanticIntent, float]
    ) -> dict[SemanticIntent, float]:
        """Reject non-finite or out-of-range thresholds before routing."""
        for intent, threshold in value.items():
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"threshold for {intent.value!r} must be finite and in [0, 1]")
        return value

    @field_validator("winner_margin")
    @classmethod
    def _finite_margin(cls, value: float) -> float:
        """Reject non-finite margins before they reach the adjudicator band."""
        if not math.isfinite(value):
            raise ValueError("winner_margin must be finite")
        return value

    def threshold_for(self, intent: SemanticIntent, default: float = 0.0) -> float:
        """Return the reviewed threshold for one class, or the default."""
        return self.class_thresholds.get(intent, default)

    @property
    def fingerprint_inputs(self) -> dict[str, object]:
        """Every material route-bank option in canonical form."""
        return self.model_dump(mode="json")


class SemanticClassifierModel(StrictModel):
    """Pinned semantic-classifier model identity: id plus immutable revision.

    The revision is an immutable commit-style digest, so a reviewed
    configuration that references this identity is reproducible; a
    non-pinned (mutable) revision is a configuration error.
    """

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(pattern=REVISION_PATTERN)


@runtime_checkable
class SemanticSafetyClassifier(Protocol):
    """Internal non-blocking semantic intent classifier boundary.

    The composite policy port (``PolicyEvaluator.evaluate``) is
    asynchronous because the semantic stage may call a local model or an
    embedding service (decision 02-authority-and-failure), so this
    boundary is asynchronous too: the composite awaits ``classify`` only
    after the deterministic stage has granted a provisional answer. The
    classifier must be deterministic-consistent and cheap, and the
    composition root owns any provider client. The classifier's decision
    is produced under the downward-only lattice — it may only restrict the
    deterministic verdict, never promote one — and on outage it must fail
    closed to the lowest-authority decision rather than raise, so a model
    outage can never block the deterministic policy.
    """

    async def classify(self, query: str) -> SemanticIntentDecision:
        """Return the bounded intent decision for one query (never raises)."""
        ...
