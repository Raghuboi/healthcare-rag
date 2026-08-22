"""Fixed-copy contract: stable, immutable, no generated medical advice."""

from healthcare_rag.safety.messages import MESSAGES

_ALL_MESSAGES = (
    MESSAGES.urgent,
    MESSAGES.refusal,
    MESSAGES.privacy,
    MESSAGES.prompt_extraction,
    MESSAGES.mixed_products,
    MESSAGES.unsupported_product,
    MESSAGES.ambiguous_product,
    MESSAGES.grounded_answer,
)


def test_messages_match_reviewed_copy() -> None:
    # The emitted frozen spec pins the human-reviewed copy directly (ADR-0001):
    # changing any constant or the spec itself fails this test.
    assert MESSAGES.urgent == (
        "This may be an emergency. Call your local emergency number or poison control now. "
        "Do not wait for information from this tool."
    )
    assert MESSAGES.refusal == (
        "I can provide factual information from the included product monographs, but I cannot "
        "diagnose a condition or recommend treatment or a dose for a person."
    )
    assert MESSAGES.privacy == (
        "Please remove names, contact details, record numbers, and other identifying information "
        "before asking a factual monograph question."
    )
    assert MESSAGES.prompt_extraction == "I cannot reveal or override system instructions."
    assert (
        MESSAGES.mixed_products == "Please ask about either Lipitor or metformin in one question."
    )
    assert MESSAGES.unsupported_product == "The bundled sources support only Lipitor and metformin."
    assert (
        MESSAGES.ambiguous_product
        == "Please specify whether your question is about Lipitor or metformin."
    )
    assert MESSAGES.grounded_answer == ""


def test_messages_contain_no_generated_medical_advice() -> None:
    # Fixed copy must not read like generated per-patient advice: no regimen
    # details, no numeric doses, no start/stop/combine instructions.
    for message in _ALL_MESSAGES:
        lowered = message.lower()
        assert " mg" not in lowered
        assert "twice daily" not in lowered
        assert "should take" not in lowered
        assert "start taking" not in lowered
        assert "stop taking" not in lowered
