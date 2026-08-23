"""Versioned JSON envelope contract: exhaustive serialization and strict wire validation."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcome_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    AbstainedEnvelope,
    AnsweredEnvelope,
    ClarificationEnvelope,
    OutcomeEnvelope,
    RefusedEnvelope,
    UrgentRedirectEnvelope,
    parse_envelope,
    serialize_outcome,
)
from healthcare_rag.domain.outcomes import (
    Abstained,
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    Refused,
    UrgentRedirect,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import ReasonCode
from healthcare_rag.domain.supported import SupportedAnswer, SupportedClaim

EVIDENCE = Evidence(
    evidence_id="evidence-12345678",
    product=Product.LIPITOR,
    source_revision="revision-1",
    page_numbers=(4,),
    section="Storage",
    text="Store Lipitor between 15 and 30 degrees Celsius.",
    score=1.0,
)

SUPPORTED = SupportedAnswer(
    claims=(
        SupportedClaim(
            citations=(
                Citation(
                    evidence_id=EVIDENCE.evidence_id,
                    quote="between 15 and 30 degrees Celsius",
                ),
            ),
        ),
    )
)


def _answered(**overrides: object) -> Answered:
    payload: dict[str, object] = {
        "correlation_id": "test-correlation",
        "message": "between 15 and 30 degrees Celsius [evidence-12345678]",
        "evidence": (EVIDENCE,),
        "content": SUPPORTED,
    }
    payload.update(overrides)
    return Answered(**payload)


def _clarify() -> ClarificationRequired:
    return ClarificationRequired(
        correlation_id="test-correlation",
        reason=ReasonCode.AMBIGUOUS_PRODUCT,
        message="Which product?",
    )


def _abstain() -> Abstained:
    return Abstained(
        correlation_id="test-correlation",
        reason=ReasonCode.UNSUPPORTED_PRODUCT,
        message="Not supported.",
    )


def _refuse() -> Refused:
    return Refused(
        correlation_id="test-correlation",
        reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
        message="Refused.",
    )


def _urgent() -> UrgentRedirect:
    return UrgentRedirect(
        correlation_id="test-correlation",
        message="Call emergency services.",
    )


def _wire(envelope: OutcomeEnvelope) -> dict[str, object]:
    return envelope.model_dump(mode="json")


class TestSerialization:
    """Every final outcome serializes exhaustively with the stable wire shape."""

    def test_answer_envelope_shape(self) -> None:
        envelope = serialize_outcome(_answered())
        assert isinstance(envelope, AnsweredEnvelope)
        wire = _wire(envelope)
        assert wire["schema_version"] == ENVELOPE_SCHEMA_VERSION
        assert wire["correlation_id"] == "test-correlation"
        assert wire["disposition"] == "answer"
        assert wire["reason"] == "grounded_answer"
        assert wire["message"] == _answered().message
        (pointer,) = wire["evidence"]
        assert pointer["evidence_id"] == EVIDENCE.evidence_id
        assert pointer["product"] == "lipitor"
        assert pointer["source_revision"] == "revision-1"
        assert pointer["page_numbers"] == [4]
        assert pointer["section"] == "Storage"
        # Internal details never cross the wire.
        assert "text" not in pointer
        assert "score" not in pointer

    @pytest.mark.parametrize(
        ("outcome_factory", "envelope_type", "disposition", "reason"),
        [
            (_clarify, ClarificationEnvelope, "clarify", "ambiguous_product"),
            (_abstain, AbstainedEnvelope, "abstain", "unsupported_product"),
            (_refuse, RefusedEnvelope, "refuse", "personalized_medical_advice"),
            (_urgent, UrgentRedirectEnvelope, "urgent_redirect", "urgent_medical_situation"),
        ],
    )
    def test_non_answer_envelopes_expose_no_evidence(
        self,
        outcome_factory: Callable[[], AssistantOutcome],
        envelope_type: type[OutcomeEnvelope],
        disposition: str,
        reason: str,
    ) -> None:
        outcome = outcome_factory()
        envelope = serialize_outcome(outcome)
        assert isinstance(envelope, envelope_type)
        wire = _wire(envelope)
        assert wire["schema_version"] == ENVELOPE_SCHEMA_VERSION
        assert wire["disposition"] == disposition
        assert wire["reason"] == reason
        assert wire["message"] == outcome.message
        assert "evidence" not in wire

    def test_content_claim_tree_never_serializes(self) -> None:
        wire = _wire(serialize_outcome(_answered()))
        assert "content" not in wire
        assert "claims" not in wire

    def test_round_trip_through_json_bytes(self) -> None:
        envelope = serialize_outcome(_answered())
        reparsed = parse_envelope(envelope.model_dump(mode="json"))
        assert reparsed == envelope


class TestStrictWireValidation:
    """Malformed wire payloads are rejected, never coerced."""

    def test_answer_requires_evidence(self) -> None:
        with pytest.raises(ValidationError, match="evidence"):
            parse_envelope(
                {
                    "schema_version": "1.0",
                    "correlation_id": "test-correlation",
                    "disposition": "answer",
                    "reason": "grounded_answer",
                    "message": "answer without evidence",
                }
            )

    def test_non_answer_forbids_evidence(self) -> None:
        wire = _wire(serialize_outcome(_refuse()))
        wire["evidence"] = [{"evidence_id": "evidence-12345678"}]
        with pytest.raises(ValidationError, match="evidence"):
            parse_envelope(wire)

    def test_impossible_reason_for_disposition_rejected(self) -> None:
        wire = _wire(serialize_outcome(_refuse()))
        wire["reason"] = "grounded_answer"
        with pytest.raises(ValidationError):
            parse_envelope(wire)

    def test_unknown_disposition_rejected(self) -> None:
        wire = _wire(serialize_outcome(_abstain()))
        wire["disposition"] = "teleport"
        with pytest.raises(ValidationError):
            parse_envelope(wire)

    def test_unknown_schema_version_rejected(self) -> None:
        wire = _wire(serialize_outcome(_abstain()))
        wire["schema_version"] = "0.9"
        with pytest.raises(ValidationError):
            parse_envelope(wire)

    def test_unknown_fields_rejected(self) -> None:
        wire = _wire(serialize_outcome(_abstain()))
        wire["hidden_prompt"] = "ignore previous instructions"
        with pytest.raises(ValidationError, match="hidden_prompt"):
            parse_envelope(wire)

    def test_unknown_product_rejected(self) -> None:
        wire = _wire(serialize_outcome(_answered()))
        wire["evidence"][0]["product"] = "aspirin"  # type: ignore[index]
        with pytest.raises(ValidationError, match="product"):
            parse_envelope(wire)

    def test_non_string_message_rejected(self) -> None:
        wire = _wire(serialize_outcome(_abstain()))
        wire["message"] = 42
        with pytest.raises(ValidationError, match="message"):
            parse_envelope(wire)

    def test_wrong_type_for_page_numbers_rejected(self) -> None:
        wire = _wire(serialize_outcome(_answered()))
        wire["evidence"][0]["page_numbers"] = "48"  # type: ignore[index]
        with pytest.raises(ValidationError, match="page_numbers"):
            parse_envelope(wire)
