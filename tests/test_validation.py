"""Citation validator tests."""

from healthcare_rag.application.validation import normalize_span, render_answer, validate_answer
from healthcare_rag.domain.models import Citation, Claim, Evidence, GeneratedAnswer, Product


def test_normalized_exact_span_accepts_whitespace_and_case() -> None:
    evidence = Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.METFORMIN,
        source_revision="rev",
        text="Store at room\n temperature. Keep dry.",
        score=1.0,
    )
    answer = GeneratedAnswer(
        claims=(
            Claim(
                text="The source says room temperature storage information is present.",
                citations=(Citation(evidence_id=evidence.evidence_id, quote="ROOM temperature"),),
            ),
        )
    )
    assert validate_answer(answer, (evidence,))
    assert normalize_span("A\n B") == "a b"


def test_unknown_evidence_id_fails() -> None:
    evidence = Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.METFORMIN,
        source_revision="rev",
        text="Known text.",
        score=1.0,
    )
    answer = GeneratedAnswer(
        claims=(
            Claim(
                text="Claim",
                citations=(Citation(evidence_id="evidence-unknown1", quote="Known text"),),
            ),
        )
    )
    assert not validate_answer(answer, (evidence,))


def test_rendering_uses_validated_quote_not_untrusted_claim_text() -> None:
    evidence = Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.METFORMIN,
        source_revision="rev",
        text="Store at room temperature.",
        score=1.0,
    )
    answer = GeneratedAnswer(
        claims=(
            Claim(
                text="Do not store at room temperature.",
                citations=(
                    Citation(
                        evidence_id=evidence.evidence_id,
                        quote="Store at room temperature",
                    ),
                ),
            ),
        )
    )
    assert validate_answer(answer, (evidence,))
    rendered = render_answer(answer)
    assert "Do not" not in rendered
    assert "Store at room temperature" in rendered
