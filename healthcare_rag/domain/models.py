"""Strict domain contracts for the healthcare assistant."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects coercion and unknown fields at trust boundaries."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Disposition(StrEnum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    REFUSE = "refuse"
    URGENT_REDIRECT = "urgent_redirect"


class ReasonCode(StrEnum):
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
    REQUEST_CANCELLED = "request_cancelled"


class Product(StrEnum):
    LIPITOR = "lipitor"
    METFORMIN = "metformin"


class UserRequest(StrictModel):
    query: str = Field(min_length=1, max_length=4_000)
    correlation_id: str = Field(min_length=8, max_length=128)


class PolicyDecision(StrictModel):
    disposition: Disposition
    reason: ReasonCode
    products: tuple[Product, ...] = ()
    message: str


class Evidence(StrictModel):
    evidence_id: str = Field(min_length=8, max_length=128)
    product: Product
    source_revision: str = Field(min_length=1, max_length=128)
    page_numbers: tuple[int, ...] = ()
    section: str | None = None
    text: str = Field(min_length=1)
    score: float = Field(ge=0)


class Citation(StrictModel):
    evidence_id: str
    quote: str = Field(min_length=1)


class Claim(StrictModel):
    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = Field(min_length=1)


class GeneratedAnswer(StrictModel):
    claims: tuple[Claim, ...] = Field(min_length=1)


class AssistantResponse(StrictModel):
    correlation_id: str
    disposition: Disposition
    reason: ReasonCode
    message: str
    evidence: tuple[Evidence, ...] = ()

    @model_validator(mode="after")
    def answer_requires_evidence(self) -> AssistantResponse:
        """Prevent an answer disposition from existing without validated evidence."""
        if self.disposition is Disposition.ANSWER and not self.evidence:
            raise ValueError("answer responses require evidence")
        if self.disposition is not Disposition.ANSWER and self.evidence:
            raise ValueError("non-answer responses cannot expose evidence")
        return self
