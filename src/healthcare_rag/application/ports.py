"""Application-owned dependency ports."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.retrieval.query_planning import QueryPlanner as QueryPlanner
from healthcare_rag.safety.decisions import PolicyDecision


@runtime_checkable
class PolicyEvaluator(Protocol):
    """Classify a request before any external dependency can be called.

    The evaluation suite observes policy decisions through this port without
    changing production behavior.
    """

    def evaluate(self, query: str) -> PolicyDecision: ...


class Retriever(Protocol):
    """Application-owned evidence retrieval boundary."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return bounded, provenance-bearing evidence for the supported products."""
        ...


class Reranker(Protocol):
    """Application-owned candidate reordering boundary."""

    async def rerank(self, query: str, candidates: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
        """Return exactly the supplied evidence IDs in a validated new order."""
        ...


class AnswerGenerator(Protocol):
    """Application-owned untrusted claim generation boundary."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Generate claims that reference only evidence supplied by the caller."""
        ...


class ConversationStore(Protocol):
    """Application-owned optional turn persistence boundary."""

    async def remember(self, query: str, response: str) -> None:
        """Store a turn only when an operator explicitly configured persistence."""
        ...


class NoOpConversationStore:
    """Default history adapter: intentionally retains nothing."""

    async def remember(self, query: str, response: str) -> None:
        """Discard the turn so default execution retains no user content."""
        del query, response
