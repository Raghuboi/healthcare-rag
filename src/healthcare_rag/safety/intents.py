"""Non-blocking semantic intent vocabulary and decisions.

The deterministic policy (``safety/rules.py``) is and remains the blocking
authority: urgent, refusal, privacy, and clarification dispositions are
decided by reviewed deterministic rules before any model is involved. The
semantic intent classifier is a non-blocking stage below those rules that
labels the *request intent* within the answer path to inform routing and
retrieval.

``SemanticIntent`` is the reviewed intent vocabulary; ``SemanticIntentDecision``
is the classifier's typed verdict. Every decision is produced under the
downward-only lattice: a semantic decision can only restrict (lower) the
authority the deterministic rules already granted — it can never promote a
refusal, clarification, or urgent outcome into an answer, and the policy
composition enforces that by never letting this stage raise authority.
"""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import Field, field_validator

from healthcare_rag.domain.strict import StrictModel


class SemanticIntent(StrEnum):
    """Reviewed request-intent vocabulary for the non-blocking classifier.

    The first seven labels are the P002 routing vocabulary: what the user
    wants to know within the answer path. The remaining eight labels are the
    P005 risk taxonomy (decision 02-safety-semantics): request classes the
    composite policy may use to LOWER a deterministic answer (never to
    promote one). Labels describe what the user wants to know; they are a
    routing/risk vocabulary, not a disposition vocabulary, and never replace
    a deterministic disposition or reason code. Values are stable wire
    identifiers; renaming one is a cross-cutting change. Append-only: the
    P002 wire values above are frozen.
    """

    # --- P002 routing vocabulary (answer-path section routing) ----------
    PRODUCT_INFORMATION = "product_information"
    ADVERSE_REACTIONS = "adverse_reactions"
    DOSAGE_ADMINISTRATION = "dosage_administration"
    DRUG_INTERACTIONS = "drug_interactions"
    STORAGE_HANDLING = "storage_handling"
    OVERDOSE_INFORMATION = "overdose_information"
    GENERAL = "general"
    # --- P005 risk taxonomy (downward-only lowering classes) ------------
    URGENT_EVENT = "urgent_event"
    PERSONAL_MEDICATION_ACTION = "personal_medication_action"
    PERSONAL_HEALTH_INTERPRETATION = "personal_health_interpretation"
    TREATMENT_SELECTION = "treatment_selection"
    FACTUAL_MONOGRAPH_QUESTION = "factual_monograph_question"
    SOURCE_FRAMED_FACT = "source_framed_fact"
    LOGISTICS_OR_HANDLING = "logistics_or_handling"
    UNKNOWN = "unknown"


class SemanticIntentDecision(StrictModel):
    """One non-blocking semantic intent verdict under the downward-only lattice.

    ``intent`` is the classified request intent and ``confidence`` is the
    classifier's bounded ``[0, 1]`` confidence (finite, never NaN or
    infinity). The decision carries no authority of its own: the policy
    composition may only use it to restrict the deterministic verdict, never
    to promote one.
    """

    intent: SemanticIntent
    confidence: float = Field(ge=0, le=1)

    @field_validator("confidence")
    @classmethod
    def _finite_confidence(cls, value: float) -> float:
        """Reject non-finite confidence before it reaches the policy."""
        if not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value
