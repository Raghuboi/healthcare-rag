"""Application-owned dependency ports."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.safety.decisions import PolicyDecision


@runtime_checkable
class PolicyEvaluator(Protocol):
    """Classify a request before any external dependency can be called."""

    def evaluate(
        self, query: str, *, current_query: str | None = None, prior_context: str = ""
    ) -> PolicyDecision | Awaitable[PolicyDecision]: ...


class Retriever(Protocol):
    """Application-owned evidence retrieval boundary."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return bounded, provenance-bearing evidence for the supported products."""
        ...


class AnswerGenerator(Protocol):
    """Application-owned untrusted claim generation boundary."""

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Generate claims that reference only evidence supplied by the caller."""
        ...
