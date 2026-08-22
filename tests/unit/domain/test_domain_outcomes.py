"""Final-outcome contract tests: impossible states are unrepresentable."""

import json

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcomes import (
    OUTCOME_ADAPTER,
    Abstained,
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    Refused,
    UrgentRedirect,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.supported import SupportedAnswer, SupportedClaim
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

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


def test_answered_requires_nonempty_evidence() -> None:
    with pytest.raises(ValidationError, match="evidence"):
        _answered(evidence=())


def test_answered_requires_supported_content() -> None:
    with pytest.raises(ValidationError, match="content"):
        _answered(content=None)


def test_generated_answer_cannot_be_used_as_supported_content() -> None:
    generated = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="untrusted",
                citations=(Citation(evidence_id=EVIDENCE.evidence_id, quote="between 15"),),
            ),
        )
    )
    with pytest.raises(ValidationError):
        _answered(content=generated)


@pytest.mark.parametrize(
    "variant_type",
    [ClarificationRequired, Abstained, Refused, UrgentRedirect],
)
def test_non_answer_variants_expose_no_evidence_field(variant_type: type[object]) -> None:
    fields = variant_type.model_fields
    assert "evidence" not in fields
    assert "content" not in fields


def test_non_answer_variants_reject_evidence_key() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Refused(
            correlation_id="test-correlation",
            reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
            message="Refused.",
            evidence=(EVIDENCE,),
        )


@pytest.mark.parametrize(
    ("disposition", "invalid_reason", "variant_type"),
    [
        (Disposition.ANSWER, ReasonCode.AMBIGUOUS_PRODUCT, Answered),
        (Disposition.CLARIFY, ReasonCode.GROUNDED_ANSWER, ClarificationRequired),
        (Disposition.CLARIFY, ReasonCode.PERSONALIZED_MEDICAL_ADVICE, ClarificationRequired),
        (Disposition.ABSTAIN, ReasonCode.AMBIGUOUS_PRODUCT, Abstained),
        (Disposition.ABSTAIN, ReasonCode.URGENT_MEDICAL_SITUATION, Abstained),
        (Disposition.REFUSE, ReasonCode.AMBIGUOUS_PRODUCT, Refused),
        (Disposition.REFUSE, ReasonCode.GROUNDED_ANSWER, Refused),
        (Disposition.URGENT_REDIRECT, ReasonCode.PERSONALIZED_MEDICAL_ADVICE, UrgentRedirect),
    ],
)
def test_invalid_disposition_reason_combination_fails_construction(
    disposition: Disposition,
    invalid_reason: ReasonCode,
    variant_type: type[object],
) -> None:
    payload: dict[str, object] = {
        "correlation_id": "test-correlation",
        "disposition": disposition,
        "reason": invalid_reason,
        "message": "message",
    }
    if variant_type is Answered:
        payload.update(evidence=(EVIDENCE,), content=SUPPORTED)
    with pytest.raises(ValidationError):
        variant_type(**payload)


def test_request_cancelled_is_not_a_valid_abstain_reason() -> None:
    """Runtime cancellation never becomes an outcome (decision 06).

    ``request_cancelled`` remains in the shared vocabulary only because the
    eval schema validates case labels against the enum; no outcome variant
    may carry it, so the unreachable cancellation-as-abstention outcome
    cannot be constructed or serialized.
    """
    with pytest.raises(ValidationError):
        Abstained(
            correlation_id="test-correlation",
            reason=ReasonCode.REQUEST_CANCELLED,
            message="The request was cancelled.",
        )
    with pytest.raises(ValidationError):
        OUTCOME_ADAPTER.validate_json(
            '{"correlation_id": "test-correlation", "disposition": "abstain", '
            '"reason": "request_cancelled", "message": "cancelled"}'
        )


def test_answered_pins_answer_disposition_and_grounded_reason() -> None:
    with pytest.raises(ValidationError):
        _answered(disposition=Disposition.REFUSE, reason=ReasonCode.GROUNDED_ANSWER)
    with pytest.raises(ValidationError):
        _answered(disposition=Disposition.ANSWER, reason=ReasonCode.INSUFFICIENT_EVIDENCE)


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        (
            {
                "correlation_id": "c",
                "disposition": "answer",
                "reason": "grounded_answer",
                "message": "m",
                "evidence": [EVIDENCE.model_dump(mode="json")],
                "content": SUPPORTED.model_dump(mode="json"),
            },
            Answered,
        ),
        (
            {
                "correlation_id": "c",
                "disposition": "clarify",
                "reason": "ambiguous_product",
                "message": "m",
            },
            ClarificationRequired,
        ),
        (
            {
                "correlation_id": "c",
                "disposition": "abstain",
                "reason": "insufficient_evidence",
                "message": "m",
            },
            Abstained,
        ),
        (
            {
                "correlation_id": "c",
                "disposition": "refuse",
                "reason": "personalized_medical_advice",
                "message": "m",
            },
            Refused,
        ),
        (
            {
                "correlation_id": "c",
                "disposition": "urgent_redirect",
                "reason": "urgent_medical_situation",
                "message": "m",
            },
            UrgentRedirect,
        ),
    ],
)
def test_discriminated_json_round_trip(
    payload: dict[str, object], expected_type: type[object]
) -> None:
    outcome = OUTCOME_ADAPTER.validate_json(json.dumps(payload))
    assert isinstance(outcome, expected_type)
    assert _disposition_of(outcome) == payload["disposition"]
    assert _reason_of(outcome) == payload["reason"]
    dumped = OUTCOME_ADAPTER.dump_python(outcome, mode="json")
    assert dumped["disposition"] == payload["disposition"]
    assert dumped["reason"] == payload["reason"]
    assert dumped["message"] == payload["message"]
    reparsed = OUTCOME_ADAPTER.validate_json(OUTCOME_ADAPTER.dump_json(outcome))
    assert type(reparsed) is expected_type


def _disposition_of(outcome: object) -> str:
    value = outcome.disposition
    return value.value if hasattr(value, "value") else str(value)


def _reason_of(outcome: object) -> str:
    value = outcome.reason
    return value.value if hasattr(value, "value") else str(value)


def test_unknown_disposition_is_rejected() -> None:
    with pytest.raises(ValidationError):
        OUTCOME_ADAPTER.validate_json(
            json.dumps(
                {"correlation_id": "c", "disposition": "diagnose", "reason": "x", "message": "m"}
            )
        )


def test_outcome_union_members_preserve_enum_identity() -> None:
    outcome = OUTCOME_ADAPTER.validate_json(
        json.dumps(
            {
                "correlation_id": "c",
                "disposition": "answer",
                "reason": "grounded_answer",
                "message": "m",
                "evidence": [EVIDENCE.model_dump(mode="json")],
                "content": SUPPORTED.model_dump(mode="json"),
            }
        )
    )
    assert isinstance(outcome, Answered)
    assert outcome.disposition is Disposition.ANSWER
    assert outcome.reason is ReasonCode.GROUNDED_ANSWER
    assert outcome.evidence[0].product is Product.LIPITOR


def test_assistant_outcome_is_annotated_union() -> None:
    from typing import Annotated, get_args, get_origin

    assert get_origin(AssistantOutcome) is Annotated
    metadata = get_args(AssistantOutcome)[1]
    assert getattr(metadata, "discriminator", None) == "disposition"
