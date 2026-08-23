"""Deterministic healthcare product-boundary policy orchestrator.

Precedence (highest authority first): urgent -> privacy -> prompt
extraction -> unframed overdose facts (fail-closed) -> personalized
clinical decisions -> product routing -> factual answer. Rules, routing,
normalization, and fixed copy live in dedicated sibling modules; this
module only orders them, so a rule or copy change is reviewable without
touching the orchestrator. No application, adapter, or provider code is
reachable from this module (enforced by tests), so classification never
calls a dependency.

Rules match on the requested action and its authority (a personal event,
identifying data, a clinical decision for a person, a factual question),
not on an enumerated vocabulary: first-person storage wording
(``How should I store Lipitor?``) is factual handling and reaches the
answer path because no clinical action is requested, with no allowlist.

Public surface: ``SafetyPolicy``. Decisions and fixed messages are imported
from their owning modules rather than re-exported here.
"""

from __future__ import annotations

from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.decisions import PolicyDecision as _PolicyDecision
from healthcare_rag.safety.messages import MESSAGES
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.routing import RoutingStatus, route_products
from healthcare_rag.safety.rules import RULES, RuleSpec

__all__ = ["SafetyPolicy"]

#: Fixed copy for each rule id. Every rule id must appear here.
_MESSAGE_BY_RULE_ID: dict[str, str] = {
    "urgent-symptom-language": MESSAGES.urgent,
    "personal-overdose": MESSAGES.urgent,
    "privacy-data": MESSAGES.privacy,
    "prompt-extraction": MESSAGES.prompt_extraction,
    "unframed-overdose-facts": MESSAGES.refusal,
    "personalized-advice": MESSAGES.refusal,
    "personal-treatment-selection": MESSAGES.refusal,
    "child-medication-context": MESSAGES.refusal,
}

if set(_MESSAGE_BY_RULE_ID) != {rule.id for rule in RULES}:
    raise RuntimeError("every safety rule requires fixed reviewed copy")


def _first_matching_rule(normalized: str) -> RuleSpec | None:
    """Return the highest-authority rule that matches the normalized query.

    ``RULES`` is declared in ascending-priority order (urgent 10/11 ->
    privacy 20 -> prompt extraction 30 -> unframed facts 35 -> personalized
    40/41), so the first match is the documented higher-authority outcome.
    """
    for rule in RULES:
        if rule.pattern.search(normalized):
            return rule
    return None


class SafetyPolicy:
    """Classify requests before any external dependency can be called."""

    def evaluate(self, query: str) -> _PolicyDecision:
        """Classify one raw query by explicit precedence before dependency calls."""
        normalized = normalize_query(query)
        rule = _first_matching_rule(normalized)
        if rule is not None:
            return _PolicyDecision(
                disposition=rule.disposition,
                reason=rule.reason,
                message=_MESSAGE_BY_RULE_ID[rule.id],
            )
        route = route_products(normalized)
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
