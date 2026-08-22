"""Typed, call-recording fakes for the LIVE application ports (Plan 011).

Only ports that exist in the application layer today are faked here:

- ``Retriever`` (``healthcare_rag.application.ports.Retriever``)
- ``AnswerGenerator`` (``healthcare_rag.application.ports.AnswerGenerator``)
- ``ConversationStore`` (``healthcare_rag.application.ports.ConversationStore``)

Fakes record every call as an immutable tuple in ``call_log`` and expose the
legacy ``calls`` counter as a property, so existing service assertions keep
working while new tests can assert exact call sequences.  Operational defects
are configured explicitly as a typed exception; ``BaseException`` is used so
``asyncio.CancelledError`` propagation can be exercised.

Reranker / event-sink / dense-retrieval ports are NOT faked here: those
production ports do not exist before Plans 009/012 (evidence-based deviation,
recorded in ``artifacts/agent-runs/011/result.json``).
"""

from __future__ import annotations

from dataclasses import dataclass

from healthcare_rag.application.errors import GenerationUnavailable, StoreUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer


@dataclass
class FakeRetriever:
    """Call-recording ``Retriever`` fake with a configurable typed defect."""

    evidence: tuple[Evidence, ...] = ()
    error: BaseException | None = None
    call_log: tuple[tuple[str, tuple[Product, ...]], ...] = ()

    @property
    def calls(self) -> int:
        return len(self.call_log)

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        self.call_log += ((query, products),)
        if self.error is not None:
            raise self.error
        return self.evidence


@dataclass
class FakeGenerator:
    """Call-recording ``AnswerGenerator`` fake with a configurable typed defect."""

    answer: GeneratedAnswer | None = None
    error: BaseException | None = None
    call_log: tuple[tuple[str, tuple[Evidence, ...]], ...] = ()

    @property
    def calls(self) -> int:
        return len(self.call_log)

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        self.call_log += ((query, evidence),)
        if self.error is not None:
            raise self.error
        if self.answer is None:
            raise GenerationUnavailable("missing fake answer")
        return self.answer


@dataclass
class RecordingHistory:
    """Call-recording ``ConversationStore`` fake.

    Without an ``error`` the store silently records ``(query, response)``
    tuples, mirroring ``NoOpConversationStore``'s retain-nothing contract at
    the assertion level (the service must decide when persistence is allowed).
    """

    error: BaseException | None = None
    call_log: tuple[tuple[str, str], ...] = ()

    @property
    def calls(self) -> int:
        return len(self.call_log)

    async def remember(self, query: str, response: str) -> None:
        self.call_log += ((query, response),)
        if self.error is not None:
            raise self.error


class StoreUnavailableHistory:
    """ConversationStore fake that fails with the typed operational error."""

    async def remember(self, query: str, response: str) -> None:
        del query, response
        raise StoreUnavailable("history store unavailable")


class DefectHistory:
    """ConversationStore fake that fails with an unexpected programming defect."""

    async def remember(self, query: str, response: str) -> None:
        del query, response
        raise RuntimeError("history defect")
