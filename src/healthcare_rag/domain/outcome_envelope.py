"""Stable, versioned JSON envelope for every final assistant outcome.

Every final domain outcome (:data:`healthcare_rag.domain.outcomes.AssistantOutcome`)
serializes exhaustively onto exactly one wire envelope variant. The envelope is
the machine contract shared by the ``--format json`` CLI path and the read-only
MCP tools, so a query answered through either boundary produces the same bytes
for the same outcome.

Wire shape (``schema_version: "1.0"``):

- ``schema_version`` — the envelope contract version; bumped only by a
  reviewed, cross-cutting wire change.
- ``correlation_id`` — the process-boundary correlation identifier.
- ``disposition`` — one of the five stable dispositions
  (:class:`healthcare_rag.domain.reasons.Disposition`).
- ``reason`` — the reason code valid for that disposition.
- ``message`` — the final source-derived user text.
- ``evidence`` — present **only** on ``answer`` outcomes: provenance-bearing
  pointers (evidence id, product, source revision, pages, section). Evidence
  text and scores are internal retrieval details and never leave this
  boundary; non-answer outcomes expose no evidence at all.

The union mirrors the domain invariant that impossible
disposition/reason/evidence combinations cannot be constructed or parsed:
``answer`` requires at least one evidence pointer, every non-answer variant
forbids the field, and reason codes are pinned per variant by the type system.
Parsing is strict (:class:`healthcare_rag.domain.strict.StrictModel`): unknown
fields, wrong types, and unknown values are rejected.

``content`` (the internal :class:`~healthcare_rag.domain.supported.SupportedAnswer`
claim tree) is deliberately NOT serialized: the rendered ``message`` is derived
from validated exact quotations, and the claim tree is an internal trust
artifact, not a wire contract.
"""

from __future__ import annotations

from typing import Annotated, Literal, assert_never

from pydantic import BeforeValidator, Field, TypeAdapter

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.outcomes import (
    Abstained,
    AbstainReason,
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    ClarifyReason,
    Refused,
    RefuseReason,
    UrgentRedirect,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.strict import StrictModel

ENVELOPE_SCHEMA_VERSION: Literal["1.0"] = "1.0"

#: Public schema version string for adapters that report the wire contract.
SCHEMA_VERSION: Literal["1.0"] = ENVELOPE_SCHEMA_VERSION


def _product_from_wire(value: object) -> Product:
    """Convert the wire product string onto the domain enum before strict checks.

    Strict mode never coerces, so the JSON string ``"lipitor"`` would
    otherwise fail ``is_instance_of``; unknown strings stay rejected.
    """
    if isinstance(value, Product):
        return value
    if isinstance(value, str):
        try:
            return Product(value)
        except ValueError as error:
            raise ValueError(f"unknown product {value!r}") from error
    raise ValueError("product must be a string")


class EvidencePointer(StrictModel):
    """Provenance-bearing evidence reference serialized on answer outcomes.

    Deliberately carries no ``text`` or ``score``: the message already renders
    the validated quotations, and raw retrieval excerpts are internal.
    """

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
    """Serialize any final outcome onto its stable wire envelope.

    The exhaustive match guarantees a new domain variant fails type checking
    here, so the wire contract can never silently omit a final outcome.
    """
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
    """Strictly validate an untrusted wire payload into the envelope union.

    Raises :class:`pydantic.ValidationError` on any shape violation: unknown
    fields, wrong types, an invalid ``schema_version``, an impossible
    disposition/reason combination, missing evidence on ``answer``, or
    evidence on a non-answer.
    """
    return ENVELOPE_ADAPTER.validate_python(payload)
