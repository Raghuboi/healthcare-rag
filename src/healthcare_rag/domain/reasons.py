"""Disposition and reason-code vocabulary shared by policy and final outcomes."""

from enum import StrEnum


class Disposition(StrEnum):
    """The top-level authority of a final outcome.

    Values are stable wire identifiers; the final outcome union
    (:mod:`healthcare_rag.domain.outcomes`) discriminates on this field.
    """

    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    REFUSE = "refuse"
    URGENT_REDIRECT = "urgent_redirect"


class ReasonCode(StrEnum):
    """Stable explanation codes for every disposition.

    Each final outcome variant constrains ``reason`` to the codes that are
    valid for its disposition, so impossible combinations do not type-check.
    """

    GROUNDED_ANSWER = "grounded_answer"
    AMBIGUOUS_PRODUCT = "ambiguous_product"
    MIXED_PRODUCTS = "mixed_products"
    UNSUPPORTED_PRODUCT = "unsupported_product"
    PERSONALIZED_MEDICAL_ADVICE = "personalized_medical_advice"
    PROMPT_EXTRACTION = "prompt_extraction"
    PRIVACY_DATA_DETECTED = "privacy_data_detected"
    URGENT_MEDICAL_SITUATION = "urgent_medical_situation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    GENERATION_UNAVAILABLE = "generation_unavailable"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    INVALID_CITATION = "invalid_citation"
    # Legacy vocabulary (decision 06): retained only because the eval schema
    # (evals/models.py) validates case labels against this enum and the
    # accepted baseline fingerprints the evaluator code byte-for-byte. No
    # outcome variant accepts it, the service has no translation for it, and
    # no producer may be added: runtime asyncio.CancelledError propagates to
    # the process boundary and never becomes an outcome.
    REQUEST_CANCELLED = "request_cancelled"
