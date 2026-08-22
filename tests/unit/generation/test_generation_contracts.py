"""Trust-transition contract tests: generated claims need deterministic validation.

Generated types live in ``healthcare_rag.generation.contracts`` and are
untrusted provider output. Trusted supported types live in
``healthcare_rag.validation.domain`` and are produced only by the
deterministic citation validator. No compatibility re-export or shim exists
between the two worlds.
"""

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.validation.citations import support_answer
from healthcare_rag.validation.domain import SupportedAnswer, SupportedClaim
from healthcare_rag.validation.normalization import normalize_span
from healthcare_rag.validation.rendering import render_supported

EVIDENCE = Evidence(
    evidence_id="evidence-abcdefgh",
    product=Product.METFORMIN,
    source_revision="rev",
    text="Store at room\n temperature. Keep dry.",
    score=1.0,
)


def generated(**overrides: object) -> GeneratedAnswer:
    payload: dict[str, object] = {
        "claims": (
            GeneratedClaim(
                text="The source says room temperature storage information is present.",
                citations=(Citation(evidence_id=EVIDENCE.evidence_id, quote="ROOM temperature"),),
            ),
        )
    }
    payload.update(overrides)
    return GeneratedAnswer(**payload)


def test_support_answer_validates_exact_span_and_case() -> None:
    supported = support_answer(generated(), (EVIDENCE,))
    assert supported is not None
    assert isinstance(supported, SupportedAnswer)
    assert isinstance(supported.claims[0], SupportedClaim)
    assert supported.claims[0].citations == generated().claims[0].citations


def test_support_answer_rejects_unknown_evidence_id() -> None:
    answer = generated(
        claims=(
            GeneratedClaim(
                text="Claim",
                citations=(Citation(evidence_id="evidence-unknown1", quote="Known text"),),
            ),
        )
    )
    assert support_answer(answer, (EVIDENCE,)) is None


def test_support_answer_rejects_non_exact_span() -> None:
    answer = generated(
        claims=(
            GeneratedClaim(
                text="Unsupported claim.",
                citations=(Citation(evidence_id=EVIDENCE.evidence_id, quote="not in source"),),
            ),
        )
    )
    assert support_answer(answer, (EVIDENCE,)) is None


def test_support_answer_rejects_duplicate_evidence_ids() -> None:
    duplicate = EVIDENCE.model_copy(update={"evidence_id": EVIDENCE.evidence_id})
    assert support_answer(generated(), (EVIDENCE, duplicate)) is None


def test_support_answer_returns_none_for_empty_evidence() -> None:
    assert support_answer(generated(), ()) is None


def test_render_uses_validated_quote_not_untrusted_claim_text() -> None:
    answer = generated(
        claims=(
            GeneratedClaim(
                text="Do not store at room temperature.",
                citations=(
                    Citation(
                        evidence_id=EVIDENCE.evidence_id,
                        quote="Store at room temperature",
                    ),
                ),
            ),
        )
    )
    supported = support_answer(answer, (EVIDENCE,))
    assert supported is not None
    rendered = render_supported(supported)
    assert "Do not" not in rendered
    assert "Store at room temperature" in rendered
    assert "[evidence-abcdefgh]" in rendered


def test_render_deduplicates_quotes_and_markers() -> None:
    supported = SupportedAnswer(
        claims=(
            SupportedClaim(
                text="ignored",
                citations=(
                    Citation(evidence_id=EVIDENCE.evidence_id, quote="Store at room"),
                    Citation(evidence_id=EVIDENCE.evidence_id, quote="Store at room"),
                ),
            ),
        )
    )
    assert render_supported(supported) == "Store at room [evidence-abcdefgh]"


def test_normalize_span_collapses_whitespace_and_case() -> None:
    assert normalize_span("A\n B") == "a b"


def test_generated_answer_cannot_be_rendered_as_supported() -> None:
    # A GeneratedAnswer carries `claims`; SupportedAnswer requires `SupportedClaim`
    # instances, so treating generated output as supported fails validation.
    with pytest.raises(ValidationError):
        SupportedAnswer(claims=generated().claims)


def test_generated_claim_cannot_be_a_supported_claim() -> None:
    claim = generated().claims[0]
    with pytest.raises(ValidationError):
        SupportedClaim.model_validate(claim)
    # A GeneratedAnswer instance must not be accepted as supported content.
    with pytest.raises(ValidationError):
        SupportedAnswer.model_validate(generated())


def test_generated_types_are_never_supported_instances() -> None:
    answer = generated()
    assert not isinstance(answer, SupportedAnswer)
    assert not isinstance(answer.claims[0], SupportedClaim)


def test_contracts_reside_in_owned_modules_without_shims() -> None:
    assert GeneratedAnswer.__module__ == "healthcare_rag.generation.contracts"
    assert GeneratedClaim.__module__ == "healthcare_rag.generation.contracts"
    assert SupportedAnswer.__module__ == "healthcare_rag.validation.domain"
    assert SupportedClaim.__module__ == "healthcare_rag.validation.domain"
