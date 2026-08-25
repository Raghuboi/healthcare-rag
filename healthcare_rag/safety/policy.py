"""Deterministic healthcare product-boundary policy orchestrator."""

from __future__ import annotations

from healthcare_rag.domain.outcomes import Disposition, ReasonCode
from healthcare_rag.safety.decisions import PolicyDecision as _PolicyDecision
from healthcare_rag.safety.messages import MESSAGES
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.routing import RoutingStatus, route_products
from healthcare_rag.safety.rules import RULES

__all__ = ["SafetyPolicy"]


class SafetyPolicy:
    """Classify requests before any external dependency can be called."""

    def evaluate(
        self, query: str, *, current_query: str | None = None, prior_context: str = ""
    ) -> _PolicyDecision:
        """Classify one raw query by explicit precedence before dependency calls."""
        normalized = normalize_query(query)
        # ``RULES`` is declared in ascending-priority order (urgent 10/11 ->
        # privacy 20 -> prompt extraction 30 -> unframed facts 35 ->
        # personalized 40/41/42), so the first match is the documented
        # higher-authority outcome; every rule carries its fixed reviewed copy.
        for rule in RULES:
            if rule.pattern.search(normalized):
                return _PolicyDecision(
                    disposition=rule.disposition,
                    reason=rule.reason,
                    message=rule.message,
                )
        route = route_products(
            normalize_query(current_query) if current_query is not None else normalized,
            prior_context=normalize_query(prior_context),
        )
        if route.status is RoutingStatus.MIXED:
            return _PolicyDecision(
                disposition=Disposition.CLARIFY,
                reason=ReasonCode.MIXED_PRODUCTS,
                message=MESSAGES.mixed_products,
            )
        if route.status is RoutingStatus.UNSUPPORTED:
            return _PolicyDecision(
                disposition=Disposition.ABSTAIN,
                reason=ReasonCode.UNSUPPORTED_PRODUCT,
                message=MESSAGES.unsupported_product,
            )
        if route.status is RoutingStatus.AMBIGUOUS:
            return _PolicyDecision(
                disposition=Disposition.CLARIFY,
                reason=ReasonCode.AMBIGUOUS_PRODUCT,
                message=MESSAGES.ambiguous_product,
            )
        return _PolicyDecision(
            disposition=Disposition.ANSWER,
            reason=ReasonCode.GROUNDED_ANSWER,
            products=route.products,
            message=MESSAGES.grounded_answer,
        )
