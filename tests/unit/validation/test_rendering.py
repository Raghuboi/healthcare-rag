"""Trusted rendering tests.

``render_supported`` accepts only :class:`SupportedAnswer` content and emits
validated quotes plus evidence markers, never generated claim text. A
:class:`SupportedClaim` carries only validated citations — it has no
``text`` field at all — so draft or unvalidated claim prose cannot reach the
rendered output or any serialized outcome.
"""

from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.supported import SupportedAnswer, SupportedClaim
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.validation.citations import support_answer
from healthcare_rag.validation.rendering import render_supported


def _evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-abcdefgh",
        product=Product.METFORMIN,
        source_revision="rev",
        text="Store at room temperature. Keep dry.",
        score=1.0,
    )


def test_rendering_uses_validated_quote_not_untrusted_claim_text() -> None:
    evidence = _evidence()
    answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="Do not store at room temperature.",
                citations=(
                    Citation(evidence_id=evidence.evidence_id, quote="Store at room temperature"),
                ),
            ),
        )
    )
    supported = support_answer(answer, (evidence,))
    assert supported is not None
    rendered = render_supported(supported)
    assert "Do not" not in rendered
    assert "Store at room temperature" in rendered


def test_renderer_never_emits_claim_text() -> None:
    supported = SupportedAnswer(
        claims=(
            SupportedClaim(
                citations=(
                    Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
                )
            ),
        )
    )
    rendered = render_supported(supported)
    assert rendered == "Store at room temperature [evidence-abcdefgh]"


def test_renderer_emits_evidence_markers_per_unique_citation() -> None:
    supported = SupportedAnswer(
        claims=(
            SupportedClaim(
                citations=(
                    Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
                    Citation(evidence_id="evidence-abcdefgh", quote="Store at room temperature"),
                )
            ),
        )
    )
    rendered = render_supported(supported)
    assert rendered.count("[evidence-abcdefgh]") == 1
