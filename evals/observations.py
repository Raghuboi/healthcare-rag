"""Behavior-neutral, content-safe stage observations (Plan 012).

Wrappers delegate to the real port and record only content-safe structure:
dispositions, reason codes, product values, chunk ids, scores, page numbers,
heading paths, source revisions, claim counts, and citation ids. Raw query
text and raw chunk text never enter observations (enforced by tests), so
aggregate logs and reports cannot leak monograph content.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationUnavailable,
    ModelOutputInvalid,
    RetrievalUnavailable,
    StoreUnavailable,
)
from healthcare_rag.application.ports import AnswerGenerator, ConversationStore, Retriever
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.safety.decisions import PolicyDecision


class PolicyEvaluator(Protocol):
    """Application-owned policy port: classify before any dependency is called."""

    def evaluate(self, query: str) -> PolicyDecision: ...


@dataclass(frozen=True)
class RankedEvidence:
    """One ranked retrieval item; metadata only, never raw text."""

    chunk_id: str
    score: float
    product: str
    source_revision: str
    page_numbers: tuple[int, ...]
    heading_path: tuple[str, ...]


@dataclass(frozen=True)
class PolicyObservation:
    disposition: str
    reason: str
    products: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalObservation:
    products: tuple[str, ...]
    limit: int
    ranked: tuple[RankedEvidence, ...]


@dataclass(frozen=True)
class RerankObservation:
    applied: bool = False
    before: tuple[str, ...] | None = None
    after: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GenerationObservation:
    claim_count: int
    citation_ids: tuple[str, ...]


@dataclass(frozen=True)
class ValidationObservation:
    supported_claims: int
    citation_ids: tuple[str, ...]
    claims_valid: tuple[bool, ...]
    citation_counts: tuple[int, ...]


@dataclass(frozen=True)
class StoreObservation:
    called: bool


@dataclass(frozen=True)
class FailureObservation:
    stage: str
    failure_class: str


@dataclass(frozen=True)
class OutcomeObservation:
    disposition: str
    reason: str
    products: tuple[str, ...]
    evidence_count: int
    cited_evidence_ids: tuple[str, ...]
    cited_pages: tuple[tuple[int, ...], ...]
    cited_headings: tuple[tuple[str, ...], ...]
    cited_revisions: tuple[str, ...]


@dataclass(frozen=True)
class CaseObservation:
    """All observations collected for one case; every field is content-safe."""

    policy: PolicyObservation | None = None
    retrieval: RetrievalObservation | None = None
    rerank: RerankObservation | None = None
    generation: GenerationObservation | None = None
    validation: ValidationObservation | None = None
    store: StoreObservation | None = None
    failures: tuple[FailureObservation, ...] = ()
    outcome: OutcomeObservation | None = None


class ObservedPolicy:
    """Record policy decisions without changing the policy's behavior."""

    def __init__(self, inner: PolicyEvaluator, record: Callable[[PolicyObservation], None]) -> None:
        self._inner = inner
        self._record = record

    def evaluate(self, query: str) -> PolicyDecision:
        decision = self._inner.evaluate(query)
        self._record(
            PolicyObservation(
                disposition=decision.disposition.value,
                reason=decision.reason.value,
                products=tuple(product.value for product in decision.products),
            )
        )
        return decision


class ObservedRetriever:
    """Record ranked evidence metadata; typed failures are recorded, then re-raised.

    ``enrich`` maps a chunk id to its heading path when the port's return type
    does not carry headings (the canonical :class:`Evidence` has pages and
    section but no heading path).
    """

    def __init__(
        self,
        inner: Retriever,
        record: Callable[[RetrievalObservation], None],
        enrich: Callable[[str], tuple[str, ...] | None] | None = None,
        record_failure: Callable[[FailureObservation], None] | None = None,
    ) -> None:
        self._inner = inner
        self._record = record
        self._enrich = enrich
        self._record_failure = record_failure

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        try:
            result = await self._inner.retrieve(query, products)
        except (CorpusUnavailable, RetrievalUnavailable) as error:
            if self._record_failure is not None:
                self._record_failure(
                    FailureObservation(stage="retrieval", failure_class=type(error).__name__)
                )
            # the stage was attempted even though it failed
            self._record(
                RetrievalObservation(
                    products=tuple(product.value for product in products),
                    limit=0,
                    ranked=(),
                )
            )
            raise
        ranked = tuple(
            RankedEvidence(
                chunk_id=item.evidence_id,
                score=item.score,
                product=item.product.value,
                source_revision=item.source_revision,
                page_numbers=item.page_numbers,
                heading_path=self._heading_path(item.evidence_id),
            )
            for item in result
        )
        self._record(
            RetrievalObservation(
                products=tuple(product.value for product in products),
                limit=len(result),
                ranked=ranked,
            )
        )
        return result

    def _heading_path(self, chunk_id: str) -> tuple[str, ...]:
        if self._enrich is None:
            return ()
        headings = self._enrich(chunk_id)
        return headings if headings is not None else ()


class ObservedGenerator:
    """Record claim counts and citation ids without changing generation."""

    def __init__(
        self,
        inner: AnswerGenerator,
        record: Callable[[GenerationObservation], None],
        record_failure: Callable[[FailureObservation], None] | None = None,
    ) -> None:
        self._inner = inner
        self._record = record
        self._record_failure = record_failure

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        try:
            answer = await self._inner.generate(query, evidence)
        except (GenerationUnavailable, ModelOutputInvalid) as error:
            if self._record_failure is not None:
                self._record_failure(
                    FailureObservation(stage="generation", failure_class=type(error).__name__)
                )
            # the stage was attempted even though it failed
            self._record(GenerationObservation(claim_count=0, citation_ids=()))
            raise
        citation_ids = tuple(
            dict.fromkeys(
                citation.evidence_id for claim in answer.claims for citation in claim.citations
            )
        )
        self._record(
            GenerationObservation(claim_count=len(answer.claims), citation_ids=citation_ids)
        )
        return answer


class ObservedStore:
    """Record whether the conversation store was called; failures re-raise."""

    def __init__(
        self,
        inner: ConversationStore,
        record: Callable[[StoreObservation], None],
        record_failure: Callable[[FailureObservation], None] | None = None,
    ) -> None:
        self._inner = inner
        self._record = record
        self._record_failure = record_failure

    async def remember(self, query: str, response: str) -> None:
        try:
            await self._inner.remember(query, response)
        except StoreUnavailable as error:
            if self._record_failure is not None:
                self._record_failure(
                    FailureObservation(stage="store", failure_class=type(error).__name__)
                )
            # the stage was attempted even though it failed
            self._record(StoreObservation(called=True))
            raise
        self._record(StoreObservation(called=True))
