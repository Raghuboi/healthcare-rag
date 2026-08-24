"""Final-outcome contract tests: impossible states are unrepresentable."""


import pytest
from pydantic import ValidationError

from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcomes import (
    Answered,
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
                    evidence_id=EVIDENCE.evidence_id, quote="between 15 and 30 degrees Celsius"
                ),
            )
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





def test_answered_pins_answer_disposition_and_grounded_reason() -> None:
    with pytest.raises(ValidationError):
        _answered(disposition=Disposition.REFUSE, reason=ReasonCode.GROUNDED_ANSWER)
    with pytest.raises(ValidationError):
        _answered(disposition=Disposition.ANSWER, reason=ReasonCode.INSUFFICIENT_EVIDENCE)



def _disposition_of(outcome: object) -> str:
    value = outcome.disposition
    return value.value if hasattr(value, "value") else str(value)


def _reason_of(outcome: object) -> str:
    value = outcome.reason
    return value.value if hasattr(value, "value") else str(value)


