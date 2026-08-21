"""Application-owned dependency ports."""

from __future__ import annotations

from typing import Protocol

from healthcare_rag.domain.models import Evidence, GeneratedAnswer, Product


class Retriever(Protocol):
    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return bounded, provenance-bearing evidence for the supported products."""
        ...


class AnswerGenerator(Protocol):
    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Generate claims that reference only evidence supplied by the caller."""
        ...


class ConversationStore(Protocol):
    async def remember(self, query: str, response: str) -> None:
        """Store a turn only when an operator explicitly configured persistence."""
        ...


class NoOpConversationStore:
    """Default history adapter: intentionally retains nothing."""

    async def remember(self, query: str, response: str) -> None:
        del query, response
