"""Final, validated assistant outcomes: reason vocabulary, discriminated union,
strict wire envelope.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, assert_never

from pydantic import BeforeValidator, Field, TypeAdapter

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.domain.supported import SupportedAnswer


class Disposition(StrEnum):
    """The top-level authority of a final outcome."""

    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    REFUSE = "refuse"
    URGENT_REDIRECT = "urgent_redirect"


class ReasonCode(StrEnum):
    """Stable explanation codes for every disposition."""

    GROUNDED_ANSWER = "grounded_answer"
    AMBIGUOUS_PRODUCT = "ambiguous_product"
    MIXED_PRODUCTS = "mixed_products"
    UNSUPPORTED_PRODUCT = "unsupported_product"
    PERSONALIZED_MEDICAL_ADVICE = "personalized_medical_advice"
    PROMPT_EXTRACTION = "prompt_extraction"
    PRIVACY_DATA_DETECTED = "privacy_data_detected"
    URGENT_MEDICAL_SITUATION = "urgent_medical_situation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    GENERATION_UNAVAILABLE = "generation_unavailable"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    INVALID_CITATION = "invalid_citation"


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
]
RefuseReason = Literal[
    ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
    ReasonCode.PROMPT_EXTRACTION,
]


class Answered(StrictModel):
    """A grounded answer with validated evidence and supported content."""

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


ENVELOPE_SCHEMA_VERSION: Literal["1.0"] = "1.0"

#: Public schema version string for adapters that report the wire contract.
SCHEMA_VERSION: Literal["1.0"] = ENVELOPE_SCHEMA_VERSION


def _product_from_wire(value: object) -> Product:
    """Convert the wire product string onto the domain enum before strict checks."""
    if isinstance(value, Product):
        return value
    if isinstance(value, str):
        try:
            return Product(value)
        except ValueError as error:
            raise ValueError(f"unknown product {value!r}") from error
    raise ValueError("product must be a string")


class EvidencePointer(StrictModel):
    """Provenance-bearing evidence reference serialized on answer outcomes."""

    evidence_id: str = Field(min_length=8, max_length=128)
    product: Annotated[Product, BeforeValidator(_product_from_wire)]
    source_revision: str = Field(min_length=1, max_length=128)
    # JSON wire shape: arrays deserialize as lists (strict mode never coerces
    # a JSON list into the domain's internal tuple representation).
    page_numbers: list[int]
    section: str | None = None


class EnvelopeBase(StrictModel):
    """Fields shared by every envelope variant."""

    schema_version: Literal["1.0"] = ENVELOPE_SCHEMA_VERSION
    correlation_id: str = Field(min_length=8, max_length=128)


class AnsweredEnvelope(EnvelopeBase):
    """Wire envelope for a grounded answer: evidence is mandatory."""

    disposition: Literal[Disposition.ANSWER] = Disposition.ANSWER
    reason: Literal[ReasonCode.GROUNDED_ANSWER] = ReasonCode.GROUNDED_ANSWER
    message: str
    # JSON wire shape: evidence arrays deserialize as lists.
    evidence: list[EvidencePointer] = Field(min_length=1)


class ClarificationEnvelope(EnvelopeBase):
    """Wire envelope for a clarification request; never carries evidence."""

    disposition: Literal[Disposition.CLARIFY] = Disposition.CLARIFY
    reason: ClarifyReason
    message: str


class AbstainedEnvelope(EnvelopeBase):
    """Wire envelope for an abstention; never carries evidence."""

    disposition: Literal[Disposition.ABSTAIN] = Disposition.ABSTAIN
    reason: AbstainReason
    message: str


class RefusedEnvelope(EnvelopeBase):
    """Wire envelope for a refusal; never carries evidence."""

    disposition: Literal[Disposition.REFUSE] = Disposition.REFUSE
    reason: RefuseReason
    message: str


class UrgentRedirectEnvelope(EnvelopeBase):
    """Wire envelope for an urgent redirect; never carries evidence."""

    disposition: Literal[Disposition.URGENT_REDIRECT] = Disposition.URGENT_REDIRECT
    reason: Literal[ReasonCode.URGENT_MEDICAL_SITUATION] = ReasonCode.URGENT_MEDICAL_SITUATION
    message: str


#: The discriminated wire union: parsing discriminates on ``disposition``, so
#: an ``answer`` payload without evidence and a non-answer payload with
#: evidence both fail strict validation.
OutcomeEnvelope = Annotated[
    AnsweredEnvelope
    | ClarificationEnvelope
    | AbstainedEnvelope
    | RefusedEnvelope
    | UrgentRedirectEnvelope,
    Field(discriminator="disposition"),
]

ENVELOPE_ADAPTER: TypeAdapter[OutcomeEnvelope] = TypeAdapter(OutcomeEnvelope)


def _pointer(evidence: Evidence) -> EvidencePointer:
    """Map domain evidence onto its wire pointer (text and score are internal)."""
    return EvidencePointer(
        evidence_id=evidence.evidence_id,
        product=evidence.product,
        source_revision=evidence.source_revision,
        page_numbers=list(evidence.page_numbers),
        section=evidence.section,
    )


def serialize_outcome(outcome: AssistantOutcome) -> OutcomeEnvelope:
    """Serialize any final outcome onto its stable wire envelope."""
    match outcome:
        case Answered():
            return AnsweredEnvelope(
                correlation_id=outcome.correlation_id,
                disposition=outcome.disposition,
                reason=outcome.reason,
                message=outcome.message,
                evidence=[_pointer(item) for item in outcome.evidence],
            )
        case ClarificationRequired():
            return ClarificationEnvelope(
                correlation_id=outcome.correlation_id,
                disposition=outcome.disposition,
                reason=outcome.reason,
                message=outcome.message,
            )
        case Abstained():
            return AbstainedEnvelope(
                correlation_id=outcome.correlation_id,
                disposition=outcome.disposition,
                reason=outcome.reason,
                message=outcome.message,
            )
        case Refused():
            return RefusedEnvelope(
                correlation_id=outcome.correlation_id,
                disposition=outcome.disposition,
                reason=outcome.reason,
                message=outcome.message,
            )
        case UrgentRedirect():
            return UrgentRedirectEnvelope(
                correlation_id=outcome.correlation_id,
                disposition=outcome.disposition,
                reason=outcome.reason,
                message=outcome.message,
            )
        case _:
            assert_never(outcome)


def parse_envelope(payload: object) -> OutcomeEnvelope:
    """Strictly validate an untrusted wire payload into the envelope union."""
    return ENVELOPE_ADAPTER.validate_python(payload)
