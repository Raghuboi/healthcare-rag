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

    The policy boundary is asynchronous (decision 02-authority-and-failure:
    ``PolicyEvaluator.evaluate`` becomes async because semantic safety may
    call a local model or service). Two implementations satisfy it:

    - the deterministic policy (``safety.policy.SafetyPolicy``) stays a
      pure synchronous component and returns the decision directly;
    - the composite policy (``adapters/safety.CompositeSafetyPolicy``) is
      asynchronous: its ``evaluate`` is a coroutine that awaits the
      semantic classifier stage.

    The application awaits the result either way, so both satisfy the
    boundary and the frozen composition root keeps passing the
    deterministic policy. The evaluation suite observes policy decisions
    through this port without changing production behavior.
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
