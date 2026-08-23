"""Semantic safety classifier contract: non-blocking, pinned, fail-closed.

``SemanticSafetyClassifier`` is the internal protocol for the semantic intent
stage of the composite safety policy. It sits below the application ports and
below the deterministic rules: the classifier is invoked only after the
deterministic high-authority rules have passed, its decision is constrained
by the downward-only lattice (it can only restrict, never promote), and it is
never the blocking authority for any disposition.

``SemanticClassifierModel`` pins the classifier's model identity (id plus
immutable commit-style revision) so a reviewed configuration is reproducible.
This module imports only stdlib, the domain, and sibling safety modules; the
model-backed adapter that implements the protocol will live in
``adapters/safety/`` and own its SDK.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import Field

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.safety.intents import SemanticIntentDecision

REVISION_PATTERN = r"^[0-9a-f]{40,64}$"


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

    The policy port (``PolicyEvaluator.evaluate``) is synchronous, so this
    boundary is synchronous too: the classifier must be deterministic-consistent
    and cheap, and the composition root owns any provider client. The
    classifier's decision is produced under the downward-only lattice — it
    may only restrict the deterministic verdict, never promote one — and on
    outage it must fail closed to the lowest-authority decision rather than
    raise, so a model outage can never block the deterministic policy.
    """

    def classify(self, query: str) -> SemanticIntentDecision:
        """Return the bounded intent decision for one query (never raises)."""
        ...
