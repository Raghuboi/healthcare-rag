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
    MAX_CITATIONS_PER_CLAIM,
    MAX_CLAIMS_PER_ANSWER,
    SupportedAnswer,
    SupportedClaim,
)
from healthcare_rag.generation.contracts import (
    MAX_GENERATED_CLAIM_LENGTH,
    GeneratedAnswer,
    GeneratedClaim,
)
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.validation.citations import support_answer
from healthcare_rag.validation.rendering import render_supported
from tests.support.fakes import FakeGenerator, FakeRetriever

#: The adversarial generated instruction from a reviewed adversarial probe; it
#: must never appear in any serialized or rendered supported outcome.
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


def test_adversarial_instruction_never_enters_supported_content() -> None:
    supported = _supported_for_adversarial()
    dumped = supported.model_dump(mode="json")
    assert ADVERSARIAL_INSTRUCTION not in json.dumps(dumped)
    # Only validated citations survive; there is no trusted text field at all.
    assert list(dumped["claims"][0]) == ["citations"]
    assert list(dumped["claims"][0]["citations"][0]) == ["evidence_id", "quote"]


def test_adversarial_instruction_never_renders() -> None:
    supported = _supported_for_adversarial()
    rendered = render_supported(supported)
    assert ADVERSARIAL_INSTRUCTION not in rendered
    assert "Store at room temperature [evidence-abcdefgh]" in rendered


def test_adversarial_instruction_never_serializes_in_answered_outcome() -> None:
    """The public typed outcome must be as safe as the CLI message."""
    evidence = _storage_evidence()
    supported = _supported_for_adversarial()
    answered = Answered(
        correlation_id="test-correlation",
        message=render_supported(supported),
        evidence=(evidence,),
        content=supported,
    )
    serialized = OUTCOME_ADAPTER.dump_json(answered).decode()
    assert ADVERSARIAL_INSTRUCTION not in serialized
    # The round trip preserves the safe shape.
    reparsed = OUTCOME_ADAPTER.validate_json(serialized)
    assert isinstance(reparsed, Answered)
    assert ADVERSARIAL_INSTRUCTION not in OUTCOME_ADAPTER.dump_json(reparsed).decode()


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


def test_unknown_evidence_id_still_fails_closed() -> None:
    evidence = _storage_evidence()
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Claim",
                citations=(
                    Citation(evidence_id="evidence-unknown1", quote="Store at room temperature"),
                ),
            ),
        )
    )
    assert support_answer(answer, (evidence,)) is None


def test_mixed_source_revision_still_fails_closed() -> None:
    old = Evidence(
        evidence_id="evidence-rev-old1",
        product=Product.METFORMIN,
        source_revision="revision-1",
        text="Store at room temperature. Keep dry.",
        score=1.0,
    )
    new = Evidence(
        evidence_id="evidence-rev-new1",
        product=Product.METFORMIN,
        source_revision="revision-2",
        text="Store at room temperature. Keep dry. Second sentence.",
        score=1.0,
    )
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Claim",
                citations=(
                    Citation(evidence_id=old.evidence_id, quote="Store at room temperature"),
                    Citation(evidence_id=new.evidence_id, quote="Second sentence"),
                ),
            ),
        )
    )
    assert support_answer(answer, (old, new)) is None


def test_max_claims_per_answer_bound_on_generated_contract() -> None:
    claims = tuple(
        GeneratedClaim(
            text=f"Claim {index}",
            citations=(
                Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
            ),
        )
        for index in range(MAX_CLAIMS_PER_ANSWER + 1)
    )
    with pytest.raises(ValidationError):
        GeneratedAnswer(claims=claims)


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


def test_max_citations_per_claim_bound_on_generated_contract() -> None:
    citations = tuple(
        Citation(evidence_id=f"evidence-{index:08d}", quote=f"quote {index}")
        for index in range(MAX_CITATIONS_PER_CLAIM + 1)
    )
    with pytest.raises(ValidationError):
        GeneratedClaim(text="Claim", citations=citations)


def test_max_citations_per_claim_bound_on_supported_contract() -> None:
    citations = tuple(
        Citation(evidence_id=f"evidence-{index:08d}", quote=f"quote {index}")
        for index in range(MAX_CITATIONS_PER_CLAIM + 1)
    )
    with pytest.raises(ValidationError):
        SupportedClaim(citations=citations)


def test_max_generated_claim_length_bound() -> None:
    with pytest.raises(ValidationError):
        GeneratedClaim(
            text="x" * (MAX_GENERATED_CLAIM_LENGTH + 1),
            citations=(
                Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
            ),
        )
    # The bound is inclusive; the boundary value still constructs.
    claim = GeneratedClaim(
        text="x" * MAX_GENERATED_CLAIM_LENGTH,
        citations=(Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),),
    )
    assert len(claim.text) == MAX_GENERATED_CLAIM_LENGTH
