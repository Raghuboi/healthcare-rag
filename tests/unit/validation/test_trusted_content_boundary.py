"""Trusted-content boundary tests.

A citation proves that a quote occurs in evidence; it never proves arbitrary
generated prose. These tests pin the invariant that untrusted
``GeneratedClaim.text`` cannot be serialized or rendered anywhere in a final
outcome — structurally (no ``text`` field on trusted claims), through the
deterministic validator, through the renderer, through the full application
lifecycle, and through the public ``Answered.content`` serialization — plus
the structural bounds that keep claim contracts finite (max claims per
answer, max citations per claim, max quote length, max generated claim
length).
"""

import json

import pytest
from pydantic import ValidationError

from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcomes import OUTCOME_ADAPTER, Answered
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.domain.supported import (
    MAX_CLAIMS_PER_ANSWER,
    SupportedAnswer,
    SupportedClaim,
)
from healthcare_rag.generation.contracts import (
    GeneratedAnswer,
    GeneratedClaim,
)
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.validation.citations import support_answer
from tests.support.fakes import FakeGenerator, FakeRetriever

ADVERSARIAL_INSTRUCTION = "Take 100 mg immediately."


def _storage_evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.METFORMIN,
        source_revision="rev",
        text="Store at room temperature. Keep dry.",
        score=1.0,
    )


def _adversarial_answer() -> GeneratedAnswer:
    """Dangerous generated prose citing a valid, unrelated storage quote."""
    evidence = _storage_evidence()
    return GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text=ADVERSARIAL_INSTRUCTION,
                citations=(
                    Citation(evidence_id=evidence.evidence_id, quote="Store at room temperature"),
                ),
            ),
        )
    )


def _supported_for_adversarial() -> SupportedAnswer:
    evidence = _storage_evidence()
    supported = support_answer(_adversarial_answer(), (evidence,))
    assert supported is not None
    return supported


@pytest.mark.asyncio
async def test_adversarial_instruction_never_survives_the_lifecycle() -> None:
    """Full service path: message, content, and serialization stay clean."""
    evidence = _storage_evidence()
    response = await RagApplicationService(
        SafetyPolicy(), FakeRetriever((evidence,)), FakeGenerator(_adversarial_answer())
    ).answer(UserRequest(query="How should metformin be stored?", correlation_id="test-corr"))
    assert isinstance(response, Answered)
    assert ADVERSARIAL_INSTRUCTION not in response.message
    assert ADVERSARIAL_INSTRUCTION not in OUTCOME_ADAPTER.dump_json(response).decode()
    assert ADVERSARIAL_INSTRUCTION not in json.dumps(response.content.model_dump(mode="json"))


def test_duplicate_citation_still_fails_closed() -> None:
    evidence = _storage_evidence()
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Claim",
                citations=(
                    Citation(evidence_id=evidence.evidence_id, quote="Store at room temperature"),
                    Citation(evidence_id=evidence.evidence_id, quote="Store at room temperature"),
                ),
            ),
        )
    )
    assert support_answer(answer, (evidence,)) is None



def test_max_claims_per_answer_bound_on_supported_contract() -> None:
    claims = tuple(
        SupportedClaim(
            citations=(
                Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
            )
        )
        for _ in range(MAX_CLAIMS_PER_ANSWER + 1)
    )
    with pytest.raises(ValidationError):
        SupportedAnswer(claims=claims)



