"""Application-owned dependency ports."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.safety.decisions import PolicyDecision


@runtime_checkable
class PolicyEvaluator(Protocol):
    """Classify a request before any external dependency can be called.

    The policy boundary is asynchronous so callers share one stable contract;
    the shipped implementation is deterministic and performs no I/O.

    The application accepts a direct decision or an awaitable so test failure
    adapters can exercise timeout and cancellation behavior through this port.
    """

    def evaluate(self, query: str) -> PolicyDecision | Awaitable[PolicyDecision]: ...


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
