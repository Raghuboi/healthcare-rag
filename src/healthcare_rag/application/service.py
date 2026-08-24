"""Authoritative fail-closed response lifecycle."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass

from healthcare_rag.application.context import policy_context, resolved_question
from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationTimedOut,
    GenerationUnavailable,
    ModelOutputInvalid,
    OperationalError,
    PolicyUnavailable,
    RetrievalUnavailable,
)
from healthcare_rag.application.ports import (
    AnswerGenerator,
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
}


@dataclass
class _StageTracker:
    """Request-local stage marker for truthful budget-expiry mapping.

    One tracker is created per :meth:`RagApplicationService.answer` call and
    is never shared between requests, so concurrent requests can each time
    out in their own stage without cross-request races. The value is
    content-free diagnostic metadata only (never user data).
    """

    stage: str = "policy"


class RagApplicationService:
    """Apply policy, retrieve, generate, validate, and render with monotonic authority.

    The service owns the per-request time budgets: when the stage budgets
    (``policy_budget_seconds`` / ``retrieval_budget_seconds`` /
    ``generation_budget_seconds``) are set — the runtime always sets them
    from the degradation configuration — each pipeline stage runs inside
    its own ``asyncio.timeout``, and the whole request runs inside one
    ``asyncio.timeout(request_budget_seconds)`` so connect/read/retry
    chains can never stack into an unbounded wait. An expired budget
    abstains with the typed error of the stage that was in flight (policy →
    :class:`PolicyUnavailable`, retrieval →
    :class:`RetrievalUnavailable`, generation → :class:`GenerationTimedOut`),
    tracked request-locally so concurrent requests never observe each
    other's stage. ``asyncio.CancelledError`` is never caught: external
    cancellation propagates to the process/request boundary unchanged (the
    timeout converts only its own internal cancellation into
    ``TimeoutError``).
    """

    def __init__(
        self,
        policy: PolicyEvaluator,
        retriever: Retriever,
        generator: AnswerGenerator,
        *,
        request_budget_seconds: float | None = None,
        policy_budget_seconds: float | None = None,
        retrieval_budget_seconds: float | None = None,
        generation_budget_seconds: float | None = None,
    ) -> None:
        self._policy = policy
        self._retriever = retriever
        self._generator = generator
        self._request_budget_seconds = request_budget_seconds
        self._policy_budget_seconds = policy_budget_seconds
        self._retrieval_budget_seconds = retrieval_budget_seconds
        self._generation_budget_seconds = generation_budget_seconds

    async def answer(self, request: UserRequest) -> AssistantOutcome:
        """Execute policy-first retrieval/generation and return one final typed outcome."""
        started = time.monotonic()
        budget = self._request_budget_seconds
        tracker = _StageTracker()
        response: AssistantOutcome
        try:
            if budget is None:
                response = await self._answer(request, tracker)
            else:
                async with asyncio.timeout(budget):
                    response = await self._answer(request, tracker)
        except TimeoutError:
            # The total request budget expired: map to the stage that was
            # in flight (this request's own tracker) so the user-visible
            # reason stays truthful. External cancellation
            # (asyncio.CancelledError) is a BaseException and is never
            # caught here.
            response = self._budget_abstain(request, tracker.stage)
        self._log_outcome(response, started)
        return response

    async def _answer(self, request: UserRequest, tracker: _StageTracker) -> AssistantOutcome:
        """One request inside (or without) the total time budget.

        Prior user turns (carried on the request, bounded to 20) resolve into
        two strings: the full conversation for safety and a focused question
        for retrieval/generation. Assistant turns are carried but never
        consumed, so prior assistant prose cannot influence any stage.
        """
        context = policy_context(request.query, request.prior_turns)
        question = resolved_question(request.query, request.prior_turns)
        try:
            decision = await self._evaluate_policy(context, tracker)
        except PolicyUnavailable as error:
            # Safety unavailable never answers: the abstention is the
            # lowest authority (closed user-visible reason vocabulary).
            self._log_degradation(request, "policy", error)
            return self._abstain(request, error.reason_code)
        except TimeoutError:
            # The policy stage budget expired: same typed abstention as any
            # other policy unavailability (lowest authority, never answers).
            budget_error = PolicyUnavailable("policy stage budget exceeded")
            self._log_degradation(request, "policy", budget_error)
            return self._abstain(request, budget_error.reason_code)
        if decision.disposition is not Disposition.ANSWER:
            # The outer :meth:`answer` logs the final outcome exactly once.
            return self._translate_decision(request.correlation_id, decision)

        tracker.stage = "retrieval"
        response: AssistantOutcome
        try:
            if self._retrieval_budget_seconds is None:
                evidence = await self._retriever.retrieve(question, decision.products)
            else:
                async with asyncio.timeout(self._retrieval_budget_seconds):
                    evidence = await self._retriever.retrieve(question, decision.products)
        except (CorpusUnavailable, RetrievalUnavailable) as error:
            self._log_degradation(request, "retrieval", error)
            response = self._abstain(request, error.reason_code)
        except TimeoutError:
            self._log_degradation(
                request, "retrieval", RetrievalUnavailable("retrieval stage budget exceeded")
            )
            response = self._abstain(request, ReasonCode.RETRIEVAL_UNAVAILABLE)
        else:
            if not evidence:
                response = self._abstain(request, ReasonCode.INSUFFICIENT_EVIDENCE)
            else:
                response = await self._generate_and_validate(request, question, evidence, tracker)
        return response

    def _budget_abstain(self, request: UserRequest, stage: str) -> Abstained:
        """Map the expired total budget to the typed error of the stage in flight."""
        if stage == "policy":
            error: PolicyUnavailable | GenerationTimedOut | RetrievalUnavailable = (
                PolicyUnavailable("request budget exceeded in the safety stage")
            )
        elif stage == "generation":
            error = GenerationTimedOut("request budget exceeded in generation")
        else:
            error = RetrievalUnavailable("request budget exceeded in retrieval")
        self._log_degradation(request, stage, error)
        return self._abstain(request, error.reason_code)

    async def _evaluate_policy(self, query: str, tracker: _StageTracker) -> PolicyDecision:
        """Evaluate the policy port, awaiting it when it is asynchronous.

        The deterministic policy returns the decision directly (pure
        synchronous component); the composite policy returns a coroutine
        (its semantic stage may call a local model or service). Both
        satisfy the port and are awaited here. When a policy stage budget
        is configured the evaluation runs inside its own
        ``asyncio.timeout``; an expiry abstains with the policy-stage
        typed error (never answers). ``asyncio.CancelledError`` is never
        caught: a cancelled request propagates to the process/request
        boundary.
        """
        tracker.stage = "policy"
        decision = self._policy.evaluate(query)
        if inspect.isawaitable(decision):
            if self._policy_budget_seconds is None:
                return await decision
            async with asyncio.timeout(self._policy_budget_seconds):
                return await decision
        return decision

    async def _generate_and_validate(
        self,
        request: UserRequest,
        question: str,
        evidence: tuple[Evidence, ...],
        tracker: _StageTracker,
    ) -> AssistantOutcome:
        """Convert untrusted generator output into supported content or abstain.

        ``question`` is the resolved retrieval/generation question (prior
        *user* turns only); assistant prose never reaches the generator.
        """
        tracker.stage = "generation"
        try:
            if self._generation_budget_seconds is None:
                generated = await self._generator.generate(question, evidence)
            else:
                async with asyncio.timeout(self._generation_budget_seconds):
                    generated = await self._generator.generate(question, evidence)
        except (GenerationUnavailable, ModelOutputInvalid) as error:
            self._log_degradation(request, "generation", error)
            return self._abstain(request, error.reason_code)
        except TimeoutError:
            budget_error = GenerationTimedOut("generation stage budget exceeded")
            self._log_degradation(request, "generation", budget_error)
            return self._abstain(request, budget_error.reason_code)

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
    def _log_degradation(request: UserRequest, stage: str, error: OperationalError) -> None:
        """Log a content-free per-request degradation signal.

        Only the stage and the typed failure class name cross the log
        boundary — never queries, evidence, messages, or stack traces.
        """
        logger.warning(
            "request_degraded correlation_id=%s stage=%s failure=%s",
            request.correlation_id,
            stage,
            type(error).__name__,
        )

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
