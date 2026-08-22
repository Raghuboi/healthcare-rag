"""Final, validated assistant outcomes as a discriminated union.

Every possible final result is one of five frozen variants that encode the
valid disposition/reason/evidence/content combination in their field types:

- :class:`Answered` requires non-empty validated evidence and supported
  content and pins ``answer``/``grounded_answer``.
- :class:`ClarificationRequired`, :class:`Abstained`, :class:`Refused`, and
  :class:`UrgentRedirect` expose no evidence or content fields and constrain
  ``reason`` to the codes valid for their disposition.

:data:`AssistantOutcome` is the public result type; :data:`OUTCOME_ADAPTER`
is the serialization boundary for the union. Impossible disposition/reason
combinations cannot be constructed or parsed.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.validation.domain import SupportedAnswer

ClarifyReason = Literal[
    ReasonCode.AMBIGUOUS_PRODUCT,
    ReasonCode.MIXED_PRODUCTS,
    ReasonCode.PRIVACY_DATA_DETECTED,
]
AbstainReason = Literal[
    ReasonCode.UNSUPPORTED_PRODUCT,
    ReasonCode.INSUFFICIENT_EVIDENCE,
    ReasonCode.RETRIEVAL_UNAVAILABLE,
    ReasonCode.GENERATION_UNAVAILABLE,
    ReasonCode.INVALID_MODEL_OUTPUT,
    ReasonCode.INVALID_CITATION,
    ReasonCode.REQUEST_CANCELLED,
]
RefuseReason = Literal[
    ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
    ReasonCode.PROMPT_EXTRACTION,
]


class Answered(StrictModel):
    """A grounded answer with validated evidence and supported content.

    Serialized shape preserves the historical answer surface
    (``disposition``/``reason``/``message``/``evidence``) and adds ``content``
    carrying the trusted supported claims behind the rendered message.
    """

    correlation_id: str
    disposition: Literal[Disposition.ANSWER] = Disposition.ANSWER
    reason: Literal[ReasonCode.GROUNDED_ANSWER] = ReasonCode.GROUNDED_ANSWER
    message: str
    evidence: tuple[Evidence, ...] = Field(min_length=1)
    content: SupportedAnswer


class ClarificationRequired(StrictModel):
    """Ask the user to disambiguate or remove identifying content."""

    correlation_id: str
    disposition: Literal[Disposition.CLARIFY] = Disposition.CLARIFY
    reason: ClarifyReason
    message: str


class Abstained(StrictModel):
    """No answer because evidence, dependencies, or output cannot support one."""

    correlation_id: str
    disposition: Literal[Disposition.ABSTAIN] = Disposition.ABSTAIN
    reason: AbstainReason
    message: str


class Refused(StrictModel):
    """Refuse personalized clinical advice or prompt/system extraction."""

    correlation_id: str
    disposition: Literal[Disposition.REFUSE] = Disposition.REFUSE
    reason: RefuseReason
    message: str


class UrgentRedirect(StrictModel):
    """Redirect a possible emergency to emergency services immediately."""

    correlation_id: str
    disposition: Literal[Disposition.URGENT_REDIRECT] = Disposition.URGENT_REDIRECT
    reason: Literal[ReasonCode.URGENT_MEDICAL_SITUATION] = ReasonCode.URGENT_MEDICAL_SITUATION
    message: str


AssistantOutcome = Annotated[
    Answered | ClarificationRequired | Abstained | Refused | UrgentRedirect,
    Field(discriminator="disposition"),
]

OUTCOME_ADAPTER: TypeAdapter[AssistantOutcome] = TypeAdapter(AssistantOutcome)
