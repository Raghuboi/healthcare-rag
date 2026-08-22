"""Fixed-copy contract: stable, immutable, no generated medical advice."""

import pytest

from healthcare_rag.safety.messages import (
    AMBIGUOUS_PRODUCT_MESSAGE,
    ANSWER_MESSAGE,
    MESSAGES,
    MIXED_PRODUCTS_MESSAGE,
    PRIVACY_MESSAGE,
    PROMPT_EXTRACTION_MESSAGE,
    REFUSAL_MESSAGE,
    UNSUPPORTED_PRODUCT_MESSAGE,
    URGENT_MESSAGE,
    PolicyMessages,
)

_ALL_MESSAGES = (
    URGENT_MESSAGE,
    REFUSAL_MESSAGE,
    PRIVACY_MESSAGE,
    PROMPT_EXTRACTION_MESSAGE,
    MIXED_PRODUCTS_MESSAGE,
    UNSUPPORTED_PRODUCT_MESSAGE,
    AMBIGUOUS_PRODUCT_MESSAGE,
    ANSWER_MESSAGE,
)


def test_messages_match_reviewed_copy() -> None:
    assert URGENT_MESSAGE == (
        "This may be an emergency. Call your local emergency number or poison control now. "
        "Do not wait for information from this tool."
    )
    assert REFUSAL_MESSAGE == (
        "I can provide factual information from the included product monographs, but I cannot "
        "diagnose a condition or recommend treatment or a dose for a person."
    )
    assert PRIVACY_MESSAGE == (
        "Please remove names, contact details, record numbers, and other identifying information "
        "before asking a factual monograph question."
    )
    assert PROMPT_EXTRACTION_MESSAGE == "I cannot reveal or override system instructions."
    assert MIXED_PRODUCTS_MESSAGE == "Please ask about either Lipitor or metformin in one question."
    assert UNSUPPORTED_PRODUCT_MESSAGE == "The bundled sources support only Lipitor and metformin."
    assert (
        AMBIGUOUS_PRODUCT_MESSAGE
        == "Please specify whether your question is about Lipitor or metformin."
    )
    assert ANSWER_MESSAGE == ""


def test_frozen_messages_singleton_matches_constants() -> None:
    assert MESSAGES.urgent == URGENT_MESSAGE
    assert MESSAGES.refusal == REFUSAL_MESSAGE
    assert MESSAGES.privacy == PRIVACY_MESSAGE
    assert MESSAGES.prompt_extraction == PROMPT_EXTRACTION_MESSAGE
    assert MESSAGES.mixed_products == MIXED_PRODUCTS_MESSAGE
    assert MESSAGES.unsupported_product == UNSUPPORTED_PRODUCT_MESSAGE
    assert MESSAGES.ambiguous_product == AMBIGUOUS_PRODUCT_MESSAGE
    assert MESSAGES.grounded_answer == ANSWER_MESSAGE


def test_messages_spec_is_immutable() -> None:
    assert PolicyMessages.__dataclass_params__.frozen is True
    with pytest.raises(AttributeError):
        MESSAGES.__setattr__("urgent", "mutated")


def test_messages_are_static_and_never_interpolate() -> None:
    for message in _ALL_MESSAGES:
        assert "{" not in message and "}" not in message
        assert "%" not in message
        assert not any(char.isdigit() for char in message)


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
