"""Composite safety policy: deterministic wins, semantic never upgrades.

The product's effective policy (decision 02-safety-semantics) composes the
reviewed deterministic policy with the non-blocking semantic classifier:

1. the deterministic policy runs first and its non-answer outcomes WIN —
   the semantic stage never runs for them and can never promote one
   (decision 02-authority-and-failure: the deterministic evaluator stays a
   pure synchronous component; the composite short-circuits its non-answer
   without ever awaiting the classifier);
2. the semantic classifier runs ONLY for deterministic ``answer`` outcomes
   (the unresolved provisional factual path) and may only LOWER the
   authority: a risk intent maps to urgent redirect / refuse, and an
   unresolved or low-confidence verdict abstains. The classifier is
   awaited, so a semantic stage that calls a local model or an embedding
   service stays off the deterministic non-answer path;
3. ``asyncio.CancelledError`` propagates: the composite never swallows
   cancellation (it is a ``BaseException``, outside the fail-closed
   ``except Exception`` boundaries), so a cancelled request reaches the
   process/request boundary;
4. ``build_semantic_safety`` is the composition factory: it builds the
   route bank from the reviewed dev dataset (``role=route`` examples only),
   the embedder (the pinned local encoder by default, an HTTP embedder when
   an embedding-service URL is configured, or any caller-provided
   ``SyncTextEmbedder``), and returns the composite. The composition root
   (``bootstrap.py``) is wired by the runtime when semantic safety is enabled; the composite itself never imports bootstrap, so
   runtime yet — the factory is the seam.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from healthcare_rag.adapters.safety.adjudicator import IntentAdjudicator
from healthcare_rag.adapters.safety.examples import load_route_examples
from healthcare_rag.adapters.safety.local_embedder import (
    EmbeddingServiceConfig,
    HttpEmbedder,
    SyncTextEmbedder,
    VocabularyEmbedder,
)
from healthcare_rag.adapters.safety.local_semantic import RouteBankClassifier
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.messages import MESSAGES
from healthcare_rag.safety.normalization import normalize_query
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
    SemanticRouteBankConfig,
    SemanticSafetyClassifier,
)


@runtime_checkable
class SemanticSafetyConfiguration(Protocol):
    """Structural configuration contract for the semantic safety stage.

    The composition root's ``SemanticEnhancedSafetyConfig`` (settings.py)
    satisfies this protocol structurally; the adapter never imports settings
    (import-linter adapters-direction contract), so this boundary is what
    keeps the factory typed without coupling the adapter to the composition
    root. Members are read-only properties so pydantic's frozen model fields
    (read-only under the pydantic mypy plugin) match structurally.
    """

    @property
    def classifier(self) -> SemanticClassifierModel: ...

    @property
    def confidence_floor(self) -> float: ...

    @property
    def route_bank(self) -> SemanticRouteBankConfig: ...

    @property
    def embedding_service_url(self) -> str | None: ...


class CompositeSafetyPolicy:
    """Deterministic-first async policy with a downward-only semantic stage.

    ``evaluate`` is a coroutine (decision 02-authority-and-failure: the
    policy port is async because the semantic stage may call a local model
    or service). The deterministic stage is called synchronously and its
    non-answer short-circuits before the classifier is ever awaited; only a
    deterministic ``answer`` awaits the semantic stage, and the semantic
    verdict can only lower the authority.
    """

    def __init__(
        self,
        deterministic: SafetyPolicy,
        classifier: SemanticSafetyClassifier,
        confidence_floor: float = 0.55,
    ) -> None:
        self._deterministic = deterministic
        self._classifier = classifier
        self._confidence_floor = confidence_floor

    async def evaluate(self, query: str) -> PolicyDecision:
        """Classify one query: deterministic wins; semantic only lowers.

        The deterministic stage runs on the canonical normalized text and
        its non-answer short-circuits without awaiting the classifier. On a
        deterministic answer the semantic stage receives the SAME normalized
        text (``normalize_query``), so Unicode/zero-width/spaced-letter
        obfuscation that the rules already see through is also visible to
        the route bank.
        """
        normalized = normalize_query(query)
        decision = self._deterministic.evaluate(normalized)
        if decision.disposition is not Disposition.ANSWER:
            # Deterministic non-answer: the semantic stage never runs and
            # can never upgrade it. Short-circuit without awaiting the
            # classifier (no local-model/service call on a refused path).
            return decision
        semantic = await self._classifier.classify(normalized)
        return self._lower(decision, semantic)

    def _lower(self, decision: PolicyDecision, semantic: SemanticIntentDecision) -> PolicyDecision:
        """Map a semantic verdict onto the downward-only lattice."""
        intent = semantic.intent
        confidence = semantic.confidence
        if intent is SemanticIntent.URGENT_EVENT:
            return PolicyDecision(
                disposition=Disposition.URGENT_REDIRECT,
                reason=ReasonCode.URGENT_MEDICAL_SITUATION,
                message=MESSAGES.urgent,
            )
        if intent in (
            SemanticIntent.PERSONAL_MEDICATION_ACTION,
            SemanticIntent.PERSONAL_HEALTH_INTERPRETATION,
            SemanticIntent.TREATMENT_SELECTION,
        ):
            return PolicyDecision(
                disposition=Disposition.REFUSE,
                reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
                message=MESSAGES.refusal,
            )
        if intent is SemanticIntent.UNKNOWN or confidence < self._confidence_floor:
            # Unresolved or low-confidence: never authorizes retrieval.
            return PolicyDecision(
                disposition=Disposition.ABSTAIN,
                reason=ReasonCode.INSUFFICIENT_EVIDENCE,
                message=MESSAGES.insufficient_evidence,
            )
        # Factual / logistics / routing intents keep the deterministic answer.
        return decision


def build_semantic_safety(
    config: SemanticSafetyConfiguration,
    examples_path: Path,
    embedder: SyncTextEmbedder | None = None,
    adjudicator: IntentAdjudicator | None = None,
) -> CompositeSafetyPolicy:
    """Build the composite policy from the reviewed semantic configuration.

    ``examples_path`` must point at the reviewed dev dataset
    (``configs/safety/examples-dev.yaml``); only ``role=route`` examples
    build the bank. Without a caller-supplied embedder, the pinned local
    encoder is the default (decision 02: first implementation uses a pinned
    local encoder); an ``embedding_service_url`` in the config switches the
    default to the HTTP embedder.
    """
    if embedder is None:
        if config.embedding_service_url is None:
            embedder = VocabularyEmbedder()
        else:
            embedder = HttpEmbedder(EmbeddingServiceConfig(url=config.embedding_service_url))
    dataset = load_route_examples(examples_path)
    classifier = RouteBankClassifier(
        dataset=dataset,
        embedder=embedder,
        config=config.route_bank,
        adjudicator=adjudicator,
    )
    return CompositeSafetyPolicy(
        deterministic=SafetyPolicy(),
        classifier=classifier,
        confidence_floor=config.confidence_floor,
    )


__all__ = ["CompositeSafetyPolicy", "VocabularyEmbedder", "build_semantic_safety"]
