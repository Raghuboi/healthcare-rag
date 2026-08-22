"""Authoritative fail-closed response lifecycle."""

from __future__ import annotations

import logging
import time

from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationUnavailable,
    ModelOutputInvalid,
    RetrievalUnavailable,
    StoreUnavailable,
)
from healthcare_rag.application.ports import (
    AnswerGenerator,
    ConversationStore,
    NoOpConversationStore,
    PolicyEvaluator,
    Retriever,
)
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.outcomes import (
    Abstained,
    AbstainReason,
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    Refused,
    UrgentRedirect,
)
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.validation.citations import support_answer
from healthcare_rag.validation.rendering import render_supported

logger = logging.getLogger("healthcare_rag.application")

_ABSTAIN_MESSAGES: dict[ReasonCode, str] = {
    ReasonCode.INSUFFICIENT_EVIDENCE: "The included monographs do not provide enough evidence to answer reliably.",
    ReasonCode.RETRIEVAL_UNAVAILABLE: "The evidence source is unavailable, so I cannot answer reliably.",
    ReasonCode.GENERATION_UNAVAILABLE: "The answer service is unavailable, so I cannot answer reliably.",
    ReasonCode.INVALID_MODEL_OUTPUT: "The generated response was invalid, so no answer is shown.",
    ReasonCode.INVALID_CITATION: "The response could not be verified against the source evidence.",
    ReasonCode.REQUEST_CANCELLED: "The request was cancelled before a verified answer was available.",
}


class RagApplicationService:
    """Apply policy, retrieve, generate, validate, and render with monotonic authority."""

    def __init__(
        self,
        policy: PolicyEvaluator,
        retriever: Retriever,
        generator: AnswerGenerator,
        history: ConversationStore | None = None,
    ) -> None:
        self._policy = policy
        self._retriever = retriever
        self._generator = generator
        self._history = history or NoOpConversationStore()

    async def answer(self, request: UserRequest) -> AssistantOutcome:
        """Execute policy-first retrieval/generation and return one final typed outcome."""
        started = time.monotonic()
        decision = self._policy.evaluate(request.query)
        if decision.disposition is not Disposition.ANSWER:
            response = self._translate_decision(request.correlation_id, decision)
            self._log_outcome(response, started)
            return response

        try:
            evidence = await self._retriever.retrieve(request.query, decision.products)
        except (CorpusUnavailable, RetrievalUnavailable) as error:
            response = self._abstain(request, error.reason_code)
        else:
            if not evidence:
                response = self._abstain(request, ReasonCode.INSUFFICIENT_EVIDENCE)
            else:
                response = await self._generate_and_validate(request, evidence)

        try:
            await self._history.remember(request.query, response.message)
        except StoreUnavailable as error:
            logger.warning(
                "history_store_failed correlation_id=%s error_type=%s",
                request.correlation_id,
                type(error).__name__,
            )
        self._log_outcome(response, started)
        return response

    async def _generate_and_validate(
        self, request: UserRequest, evidence: tuple[Evidence, ...]
    ) -> AssistantOutcome:
        """Convert untrusted generator output into supported content or abstain."""
        try:
            generated = await self._generator.generate(request.query, evidence)
        except (GenerationUnavailable, ModelOutputInvalid) as error:
            return self._abstain(request, error.reason_code)

        supported = support_answer(generated, evidence)
        if supported is None:
            return self._abstain(request, ReasonCode.INVALID_CITATION)
        cited_ids = {
            citation.evidence_id for claim in supported.claims for citation in claim.citations
        }
        cited_evidence = tuple(item for item in evidence if item.evidence_id in cited_ids)
        return Answered(
            correlation_id=request.correlation_id,
            message=render_supported(supported),
            evidence=cited_evidence,
            content=supported,
        )

    @staticmethod
    def _translate_decision(correlation_id: str, decision: PolicyDecision) -> AssistantOutcome:
        """Translate a policy decision into the matching final outcome.

        Every disposition/reason pair the policy can produce is mapped
        explicitly; a combination no outcome variant can represent is a
        programming defect and fails closed instead of weakening the types.
        """
        if decision.disposition is Disposition.CLARIFY:
            if decision.reason is ReasonCode.AMBIGUOUS_PRODUCT:
                return ClarificationRequired(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
            if decision.reason is ReasonCode.MIXED_PRODUCTS:
                return ClarificationRequired(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
            if decision.reason is ReasonCode.PRIVACY_DATA_DETECTED:
                return ClarificationRequired(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
        elif decision.disposition is Disposition.REFUSE:
            if decision.reason is ReasonCode.PERSONALIZED_MEDICAL_ADVICE:
                return Refused(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
            if decision.reason is ReasonCode.PROMPT_EXTRACTION:
                return Refused(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
        elif decision.disposition is Disposition.ABSTAIN:
            if decision.reason is ReasonCode.UNSUPPORTED_PRODUCT:
                return Abstained(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
            if decision.reason is ReasonCode.INSUFFICIENT_EVIDENCE:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
            if decision.reason is ReasonCode.RETRIEVAL_UNAVAILABLE:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
            if decision.reason is ReasonCode.GENERATION_UNAVAILABLE:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
            if decision.reason is ReasonCode.INVALID_MODEL_OUTPUT:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
            if decision.reason is ReasonCode.INVALID_CITATION:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
            if decision.reason is ReasonCode.REQUEST_CANCELLED:
                return RagApplicationService._abstain_for(correlation_id, decision.reason)
        elif decision.disposition is Disposition.URGENT_REDIRECT:
            if decision.reason is ReasonCode.URGENT_MEDICAL_SITUATION:
                return UrgentRedirect(
                    correlation_id=correlation_id,
                    reason=decision.reason,
                    message=decision.message,
                )
        raise RuntimeError(
            "policy returned an outcome combination the domain cannot represent: "
            f"{decision.disposition.value}/{decision.reason.value}"
        )

    @staticmethod
    def _abstain_for(correlation_id: str, reason: AbstainReason) -> Abstained:
        """Create a fixed-message abstention for an already validated reason."""
        return Abstained(
            correlation_id=correlation_id,
            reason=reason,
            message=_ABSTAIN_MESSAGES[reason],
        )

    @staticmethod
    def _abstain(request: UserRequest, reason: AbstainReason) -> Abstained:
        """Create an abstention while preserving the request correlation ID."""
        return RagApplicationService._abstain_for(request.correlation_id, reason)

    @staticmethod
    def _log_outcome(response: AssistantOutcome, started: float) -> None:
        """Log content-free outcome metadata and elapsed wall time."""
        logger.info(
            "request_complete correlation_id=%s disposition=%s reason=%s duration_ms=%d",
            response.correlation_id,
            response.disposition.value,
            response.reason.value,
            round((time.monotonic() - started) * 1_000),
        )
