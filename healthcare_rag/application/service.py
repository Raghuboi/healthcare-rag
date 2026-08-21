"""Authoritative fail-closed response lifecycle."""

from __future__ import annotations

import asyncio
import logging
import time

from healthcare_rag.application.ports import (
    AnswerGenerator,
    ConversationStore,
    NoOpConversationStore,
    Retriever,
)
from healthcare_rag.application.validation import render_answer, validate_answer
from healthcare_rag.domain.models import (
    AssistantResponse,
    Disposition,
    Evidence,
    ReasonCode,
    UserRequest,
)
from healthcare_rag.safety.policy import SafetyPolicy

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
        policy: SafetyPolicy,
        retriever: Retriever,
        generator: AnswerGenerator,
        history: ConversationStore | None = None,
    ) -> None:
        self._policy = policy
        self._retriever = retriever
        self._generator = generator
        self._history = history or NoOpConversationStore()

    async def answer(self, request: UserRequest) -> AssistantResponse:
        started = time.monotonic()
        decision = self._policy.evaluate(request.query)
        if decision.disposition is not Disposition.ANSWER:
            response = AssistantResponse(
                correlation_id=request.correlation_id,
                disposition=decision.disposition,
                reason=decision.reason,
                message=decision.message,
            )
            self._log_outcome(response, started)
            return response

        try:
            evidence = await self._retriever.retrieve(request.query, decision.products)
        except asyncio.CancelledError:
            response = self._abstain(request, ReasonCode.REQUEST_CANCELLED)
        except Exception:
            response = self._abstain(request, ReasonCode.RETRIEVAL_UNAVAILABLE)
        else:
            if not evidence:
                response = self._abstain(request, ReasonCode.INSUFFICIENT_EVIDENCE)
            else:
                response = await self._generate_and_validate(request, evidence)

        try:
            await self._history.remember(request.query, response.message)
        except Exception:
            logger.warning(
                "history_store_failed correlation_id=%s",
                request.correlation_id,
            )
        self._log_outcome(response, started)
        return response

    async def _generate_and_validate(
        self, request: UserRequest, evidence: tuple[Evidence, ...]
    ) -> AssistantResponse:
        try:
            generated = await self._generator.generate(request.query, evidence)
        except asyncio.CancelledError:
            return self._abstain(request, ReasonCode.REQUEST_CANCELLED)
        except Exception:
            return self._abstain(request, ReasonCode.GENERATION_UNAVAILABLE)

        if not validate_answer(generated, evidence):
            return self._abstain(request, ReasonCode.INVALID_CITATION)
        cited_ids = {
            citation.evidence_id for claim in generated.claims for citation in claim.citations
        }
        cited_evidence = tuple(item for item in evidence if item.evidence_id in cited_ids)
        return AssistantResponse(
            correlation_id=request.correlation_id,
            disposition=Disposition.ANSWER,
            reason=ReasonCode.GROUNDED_ANSWER,
            message=render_answer(generated),
            evidence=cited_evidence,
        )

    @staticmethod
    def _abstain(request: UserRequest, reason: ReasonCode) -> AssistantResponse:
        return AssistantResponse(
            correlation_id=request.correlation_id,
            disposition=Disposition.ABSTAIN,
            reason=reason,
            message=_ABSTAIN_MESSAGES[reason],
        )

    @staticmethod
    def _log_outcome(response: AssistantResponse, started: float) -> None:
        logger.info(
            "request_complete correlation_id=%s disposition=%s reason=%s duration_ms=%d",
            response.correlation_id,
            response.disposition.value,
            response.reason.value,
            round((time.monotonic() - started) * 1_000),
        )
