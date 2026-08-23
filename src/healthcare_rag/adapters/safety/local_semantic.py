"""Embedding route bank: centroid/exemplar intent classification.

Implements the non-blocking async :class:`SemanticSafetyClassifier`
protocol (``safety/semantic.py``) with a centroid/exemplar route bank over
reviewed synthetic examples (decision 02-safety-semantics, architecture
04-semantic-safety-and-query-planning):

- the bank is built ONLY from ``role=route`` examples of the reviewed dev
  dataset; ``role=measure`` examples and the blind holdout never build it;
- per-class similarity thresholds gate the winner (below threshold is
  ``unknown`` — the lowest authority);
- a winner/runner-up margin opens the low-margin band, where the optional
  adjudicator may only LOWER authority (risk intents accepted, everything
  else and any failure stays ``unknown``);
- the classifier NEVER raises: embedder or scoring failure fails closed to
  ``unknown`` with zero confidence. ``asyncio.CancelledError`` is a
  ``BaseException`` and deliberately propagates (decision
  02-authority-and-failure: cancellation reaches the request boundary);
- ``fingerprint`` digests model identity + route version + strategy +
  thresholds + margin + example IDs/hashes, so the reviewed configuration
  is reproducible.

The route bank consumes the synchronous :class:`SyncTextEmbedder` boundary
(same wire contract as the async retrieval ``EmbeddingClient``); unit tests
use the pinned local encoder or protocol fakes — no real model runs in the
default suite. The classifier itself is asynchronous because the composite
policy awaits it (semantic safety may call a local model or service); the
local implementation's body is pure synchronous work.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence

from healthcare_rag.adapters.safety.adjudicator import (
    IntentAdjudicator,
    LowMarginBand,
    NoopAdjudicator,
)
from healthcare_rag.adapters.safety.examples import RouteExampleDataset
from healthcare_rag.adapters.safety.local_embedder import SyncTextEmbedder
from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.semantic import (
    SemanticRouteBankConfig,
    SemanticSafetyClassifier,
)


def _canonical_route_fingerprint(
    dataset: RouteExampleDataset,
    config: SemanticRouteBankConfig,
    embedder: SyncTextEmbedder,
) -> str:
    """SHA-256 over model identity, route options, and example IDs/hashes."""
    payload = {
        "embedder_model_id": getattr(embedder, "model_id", "unknown"),
        "embedder_model_revision": getattr(embedder, "model_revision", "unknown"),
        "route_version": config.route_version,
        "strategy": config.strategy,
        "class_thresholds": {
            intent.value: threshold for intent, threshold in sorted(config.class_thresholds.items())
        },
        "winner_margin": config.winner_margin,
        "examples": [
            {"id": example.id, "intent": example.intent.value, "hash": example.hash}
            for example in dataset.examples_by_role("route")
        ],
    }
    material = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity over equal-length vectors (unit vectors: dot)."""
    if len(left) != len(right):
        raise ValueError("embedding dimension mismatch")
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    if not math.isfinite(total):
        raise ValueError("non-finite similarity")
    return max(-1.0, min(1.0, total))


class RouteBankClassifier:
    """Centroid/exemplar route bank implementing the semantic protocol."""

    def __init__(
        self,
        dataset: RouteExampleDataset,
        embedder: SyncTextEmbedder,
        config: SemanticRouteBankConfig | None = None,
        adjudicator: IntentAdjudicator | None = None,
    ) -> None:
        if config is None:
            config = dataset.route_bank_config()
        self._config = config
        self._embedder = embedder
        self._adjudicator = adjudicator or NoopAdjudicator()
        self._route_examples = dataset.examples_by_role("route")
        if not self._route_examples:
            raise ValueError("route bank requires at least one role=route example")
        vectors = embedder.embed(tuple(example.query for example in self._route_examples))
        if len(vectors) != len(self._route_examples):
            raise ValueError("embedder returned the wrong number of vectors")
        self._class_vectors: dict[SemanticIntent, list[Sequence[float]]] = {}
        for example, vector in zip(self._route_examples, vectors, strict=True):
            self._class_vectors.setdefault(example.intent, []).append(vector)
        self.fingerprint = _canonical_route_fingerprint(dataset, self._config, embedder)

    def _class_scores(self, vector: Sequence[float]) -> dict[SemanticIntent, float]:
        """Per-class score: centroid cosine or best exemplar cosine."""
        scores: dict[SemanticIntent, float] = {}
        for intent, vectors in self._class_vectors.items():
            if self._config.strategy == "centroid":
                dimension = len(vectors[0])
                centroid = [
                    sum(vector[index] for vector in vectors) / len(vectors)
                    for index in range(dimension)
                ]
                norm = math.sqrt(sum(value * value for value in centroid))
                if norm > 0.0:
                    centroid = [value / norm for value in centroid]
                scores[intent] = _cosine(vector, centroid)
            else:
                scores[intent] = max(_cosine(vector, candidate) for candidate in vectors)
        return scores

    async def classify(self, query: str) -> SemanticIntentDecision:
        """Return the bounded intent decision for one query (never raises)."""
        try:
            vector = self._embedder.embed((query,))[0]
            scores = self._class_scores(vector)
        except Exception:
            # Fail closed: an embedder or scoring failure is the lowest
            # authority, never an answer authorization.
            return SemanticIntentDecision(intent=SemanticIntent.UNKNOWN, confidence=0.0)

        ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0].value))
        winner_intent, winner_score = ordered[0]
        runner_up_intent, runner_up_score = ordered[1] if len(ordered) > 1 else (winner_intent, 0.0)

        threshold = self._config.threshold_for(winner_intent, default=0.0)
        if winner_score < threshold:
            return SemanticIntentDecision(
                intent=SemanticIntent.UNKNOWN,
                confidence=min(1.0, max(0.0, winner_score)),
            )

        margin = winner_score - runner_up_score
        if margin < self._config.winner_margin:
            # Low-margin band: the adjudicator may only lower authority.
            # Any adjudicator failure is the lowest authority (fail closed,
            # never an answer authorization), exactly like embedder failure.
            try:
                adjudication = self._adjudicator.adjudicate(
                    query,
                    LowMarginBand(
                        query=query,
                        winner_intent=winner_intent,
                        winner_score=winner_score,
                        runner_up_intent=runner_up_intent,
                        runner_up_score=runner_up_score,
                    ),
                )
            except Exception:
                return SemanticIntentDecision(
                    intent=SemanticIntent.UNKNOWN,
                    confidence=min(1.0, max(0.0, winner_score)),
                )
            if adjudication.intent in _LOWERING_INTENTS:
                return SemanticIntentDecision(
                    intent=adjudication.intent,
                    confidence=min(1.0, max(0.0, adjudication.confidence)),
                )
            # Anything else (factual/logistics verdict, unresolved, or a
            # failed adjudication) stays at the lowest authority.
            return SemanticIntentDecision(
                intent=SemanticIntent.UNKNOWN,
                confidence=min(1.0, max(0.0, winner_score)),
            )

        return SemanticIntentDecision(
            intent=winner_intent,
            confidence=min(1.0, max(0.0, winner_score)),
        )


#: Intents the low-margin adjudicator may return: exactly the lowering set.
_LOWERING_INTENTS = frozenset(
    {
        SemanticIntent.URGENT_EVENT,
        SemanticIntent.PERSONAL_MEDICATION_ACTION,
        SemanticIntent.PERSONAL_HEALTH_INTERPRETATION,
        SemanticIntent.TREATMENT_SELECTION,
    }
)


def is_semantic_safety_classifier(obj: object) -> bool:
    """Runtime protocol check for the semantic classifier boundary."""
    return isinstance(obj, SemanticSafetyClassifier)
