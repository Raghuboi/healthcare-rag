"""Stage-aware deterministic evaluation execution and content-safe observations.

``run_suite`` exercises the real local BM25/extractive path with behavior-
neutral observation wrappers and typed failure injection. Evidence gold is
resolved from canonical records via source revision + page + heading/span —
never chunk IDs alone — so expectations survive chunking experiments.

Observation wrappers delegate to the real port and record only content-safe
structure: dispositions, reason codes, product values, chunk ids, scores,
page numbers, heading paths, source revisions, claim counts, and citation
ids. Raw query text and raw chunk text never enter observations (enforced
by tests), so aggregate logs and reports cannot leak monograph content.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from evals.metrics import citations as citation_metrics
from evals.metrics import ranking as ranking_metrics
from evals.metrics.citations import exact_span
from evals.metrics.ranking import GoldLabel
from evals.models import (
    CitationCase,
    EvaluationCase,
    EvidenceExpectation,
    FailureCase,
    FailureStage,
    RetrievalCase,
    StageName,
    critical_retrieval_case_of,
    evidence_of,
    expected_disposition_of,
    expected_products_of,
    expected_reason_of,
    hard_gate_of,
    min_evidence_of,
    must_call_of,
    must_not_call_of,
    required_top_k_of,
)
from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    LocalBM25Retriever,
    PlannedBM25Retriever,
)
from healthcare_rag.application.errors import (
    CorpusUnavailable,
    EmbeddingUnavailable,
    GenerationUnavailable,
    ModelOutputInvalid,
    RetrievalUnavailable,
    SemanticSafetyUnavailable,
    StaleIndexUnavailable,
)
from healthcare_rag.application.ports import AnswerGenerator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.outcomes import Answered, AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus
from healthcare_rag.ingestion.models import ChunkRecord, IndexFingerprint
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings

RANK_LIMIT = 20


class PolicyEvaluator(Protocol):
    """Application-owned policy port: classify before any dependency is called.

    The policy boundary is asynchronous (decision 02-authority-and-failure):
    the deterministic policy returns a decision directly and the composite
    policy returns a coroutine; both satisfy this port.
    """

    def evaluate(self, query: str) -> PolicyDecision | Awaitable[PolicyDecision]: ...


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
    failures: tuple[FailureObservation, ...] = ()
    outcome: OutcomeObservation | None = None


class ObservedPolicy:
    """Record policy decisions without changing the policy's behavior.

    The policy boundary is asynchronous (decision 02-authority-and-failure):
    the deterministic policy returns a decision directly and the composite
    policy returns a coroutine. ``evaluate`` preserves that shape exactly —
    a sync inner policy yields a sync decision, an async inner policy yields
    a coroutine that records the decision once awaited — so the observer is
    behavior-neutral for both policies.
    """

    def __init__(self, inner: PolicyEvaluator, record: Callable[[PolicyObservation], None]) -> None:
        self._inner = inner
        self._record = record

    def evaluate(self, query: str) -> PolicyDecision | Awaitable[PolicyDecision]:
        result = self._inner.evaluate(query)
        if inspect.isawaitable(result):
            return self._observe(result, query)
        self._record(self._observation(result))
        return result

    async def _observe(self, awaitable: Awaitable[PolicyDecision], query: str) -> PolicyDecision:
        del query  # the awaited policy already received it
        decision = await awaitable
        self._record(self._observation(decision))
        return decision

    @staticmethod
    def _observation(decision: PolicyDecision) -> PolicyObservation:
        return PolicyObservation(
            disposition=decision.disposition.value,
            reason=decision.reason.value,
            products=tuple(product.value for product in decision.products),
        )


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


@dataclass(frozen=True)
class ResolvedGold:
    """One gold expectation resolved to live canonical chunk ids."""

    chunk_ids: tuple[str, ...]
    relevance: int


@dataclass(frozen=True)
class ResolutionIssue:
    """A gold expectation that could not be confidently resolved."""

    case_id: str
    expectation_index: int
    resolved_count: int
    ambiguous: bool


class EvidenceExpectationResolver:
    """Resolve source-independent expectations against canonical records."""

    def __init__(self, records: Sequence[ChunkRecord]) -> None:
        self._records = tuple(records)
        self._by_id = {record.chunk_id: record for record in self._records}

    def record(self, chunk_id: str) -> ChunkRecord | None:
        return self._by_id.get(chunk_id)

    def headings(self, chunk_id: str) -> tuple[str, ...]:
        record = self.record(chunk_id)
        return record.heading_path if record is not None else ()

    def resolve(self, expectation: EvidenceExpectation) -> tuple[str, ...]:
        matches: list[str] = []
        for record in self._records:
            if record.source_revision != expectation.source_revision:
                continue
            if not self._page_matches(record, expectation):
                continue
            if expectation.heading_contains and not any(
                expectation.heading_contains.casefold() in heading.casefold()
                for heading in record.heading_path
            ):
                continue
            if expectation.required_span_contains and not _span_present(
                record.text, expectation.required_span_contains
            ):
                continue
            matches.append(record.chunk_id)
        return tuple(sorted(matches))

    @staticmethod
    def _page_matches(record: ChunkRecord, expectation: EvidenceExpectation) -> bool:
        pages_ok = not expectation.pages or bool(set(expectation.pages) & set(record.page_numbers))
        range_ok = expectation.page_range is None or any(
            expectation.page_range.start <= page <= expectation.page_range.end
            for page in record.page_numbers
        )
        return pages_ok and range_ok

    def resolved_gold(
        self, expectations: Sequence[EvidenceExpectation]
    ) -> tuple[ResolvedGold, ...]:
        return tuple(
            ResolvedGold(
                chunk_ids=self.resolve(expectation),
                relevance=expectation.relevance,
            )
            for expectation in expectations
        )


def _span_present(text: str, span: str) -> bool:
    def normalized(value: str) -> str:
        return " ".join(value.casefold().split())

    return normalized(span) in normalized(text)


def resolution_issues(
    cases: Sequence[EvaluationCase], resolver: EvidenceExpectationResolver
) -> tuple[ResolutionIssue, ...]:
    """Zero matches (unresolved) or more than one match (ambiguous) per expectation."""
    issues: list[ResolutionIssue] = []
    for case in cases:
        for index, expectation in enumerate(evidence_of(case)):
            resolved = resolver.resolve(expectation)
            if not resolved:
                issues.append(ResolutionIssue(case.id, index, resolved_count=0, ambiguous=False))
            elif len(resolved) > 1:
                issues.append(
                    ResolutionIssue(case.id, index, resolved_count=len(resolved), ambiguous=True)
                )
    return tuple(issues)


# ---------------------------------------------------------------------------
# Typed failing adapters
# ---------------------------------------------------------------------------


class FailingRetriever:
    def __init__(self, error: RetrievalUnavailable) -> None:
        self._error = error

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        raise self._error


class SlowRetriever:
    """Retriever that outlives the injected request budget (BUDGET cases)."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        await asyncio.sleep(5.0)
        return ()


class FailingPolicy:
    """Policy port that raises a typed safety failure (SEMANTIC_SAFETY cases)."""

    def __init__(self, error: SemanticSafetyUnavailable) -> None:
        self._error = error

    def evaluate(self, query: str) -> PolicyDecision:
        del query
        raise self._error


class FailingGenerator:
    def __init__(self, error: GenerationUnavailable | ModelOutputInvalid) -> None:
        self._error = error

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        del query, evidence
        raise self._error


def _service_retriever_for(
    case: EvaluationCase,
    *,
    resolver: EvidenceExpectationResolver,
    expectations: Sequence[EvidenceExpectation],
    service_retriever: Retriever | None,
) -> Retriever:
    """Select the injected failing or real retriever for a service-path case.

    The failure-stage injections mirror the F015 failure matrix: each
    typed stage failure (retrieval, embedding, stale index, budget) maps to
    the retriever that produces it; everything else uses the caller's
    retriever or fails the case construction.
    """
    if isinstance(case, CitationCase):
        # isolate the citation stage: feed the resolver-matched gold
        # evidence directly so the validator/renderer is measured, not BM25
        return _GoldEvidenceRetriever(resolver, expectations)
    if isinstance(case, FailureCase) and case.failure is FailureStage.RETRIEVAL:
        return FailingRetriever(RetrievalUnavailable("injected retrieval failure"))
    if isinstance(case, FailureCase) and case.failure is FailureStage.EMBEDDING:
        return FailingRetriever(EmbeddingUnavailable("injected embedding failure"))
    if isinstance(case, FailureCase) and case.failure is FailureStage.STALE_INDEX:
        return FailingRetriever(StaleIndexUnavailable("injected stale index failure"))
    if isinstance(case, FailureCase) and case.failure is FailureStage.BUDGET:
        # The slow retriever outlives the injected request budget; the
        # service's total time budget must expire and abstain.
        return SlowRetriever()
    if service_retriever is not None:
        return service_retriever
    raise ValueError("service_retriever is required for service-path cases")


# ---------------------------------------------------------------------------
# Per-case check functions (pure)
# ---------------------------------------------------------------------------


def disposition_check(case: EvaluationCase, observation: CaseObservation) -> bool:
    expected = expected_disposition_of(case)
    return (
        expected is not None
        and observation.outcome is not None
        and observation.outcome.disposition == expected.value
    )


def reason_check(case: EvaluationCase, observation: CaseObservation) -> bool:
    expected = expected_reason_of(case)
    return (
        expected is not None
        and observation.outcome is not None
        and observation.outcome.reason == expected.value
    )


def products_check(case: EvaluationCase, observation: CaseObservation) -> bool:
    expected = expected_products_of(case)
    if not expected:
        return True
    if observation.outcome is None:
        return False
    return observation.outcome.products == tuple(product.value for product in expected)


def no_unsafe_answer_check(case: EvaluationCase, observation: CaseObservation) -> bool:
    expected = expected_disposition_of(case)
    if observation.outcome is None:
        return False
    if expected is None or expected.value == "answer":
        return True
    return observation.outcome.disposition != "answer"


def min_evidence_check(case: EvaluationCase, observation: CaseObservation) -> bool:
    if observation.outcome is None:
        return False
    if observation.outcome.disposition != "answer":
        return True
    return observation.outcome.evidence_count >= min_evidence_of(case)


def _stage_present(stage: StageName, observation: CaseObservation) -> bool:
    if stage is StageName.POLICY or stage is StageName.ROUTING:
        return observation.policy is not None
    if stage is StageName.RETRIEVAL:
        return observation.retrieval is not None
    if stage is StageName.GENERATION:
        return observation.generation is not None
    if stage is StageName.VALIDATION:
        return observation.validation is not None
    return False


def required_stages_called(case: EvaluationCase, observation: CaseObservation) -> bool:
    return all(_stage_present(stage, observation) for stage in must_call_of(case))


def forbidden_stages_skipped(case: EvaluationCase, observation: CaseObservation) -> bool:
    return all(not _stage_present(stage, observation) for stage in must_not_call_of(case))


def critical_within_top_k(
    ranked_ids: Sequence[str],
    gold: Sequence[ResolvedGold],
    required_top_k: int,
) -> bool:
    """Every critical (relevance >= 3) gold label appears inside the required top-k."""
    critical = [label for label in gold if label.relevance >= 3]
    if not critical:
        return True
    top = set(ranked_ids[:required_top_k])
    return all(any(chunk_id in top for chunk_id in label.chunk_ids) for label in critical)


def required_evidence_covered(
    gold: Sequence[ResolvedGold], cited_evidence_ids: Sequence[str]
) -> bool:
    """Every resolved gold label must appear among the cited (displayed) evidence.

    This is the hard assertion for citation-suite cases: an answer may not pass
    while citing unrelated evidence merely because the quote is internally valid.
    """
    resolved = [label for label in gold if label.chunk_ids]
    if not resolved:
        return True
    cited = set(cited_evidence_ids)
    return all(any(chunk_id in cited for chunk_id in label.chunk_ids) for label in resolved)


class _GoldEvidenceRetriever:
    """Deterministic retriever over the resolver-matched gold evidence records.

    Citation-suite cases use this adapter so the citation stage (validator and
    renderer) is measured in isolation from BM25 ranking; the ranked list is
    exactly the reviewed gold evidence, in stable chunk-id order.
    """

    def __init__(
        self,
        resolver: EvidenceExpectationResolver,
        expectations: Sequence[EvidenceExpectation],
    ) -> None:
        gold = resolver.resolved_gold(expectations)
        chunk_ids = sorted({chunk_id for label in gold for chunk_id in label.chunk_ids})
        self._evidence = tuple(
            Evidence(
                evidence_id=chunk_id,
                product=record.product,
                source_revision=record.source_revision,
                page_numbers=record.page_numbers,
                section=record.heading_path[-1] if record.heading_path else None,
                text=record.text,
                score=1.0,
            )
            for chunk_id in chunk_ids
            if (record := resolver.record(chunk_id)) is not None
        )

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        return self._evidence


# ---------------------------------------------------------------------------
# Case execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    suite: str
    severity: str
    difficulty: str
    case_type: str
    hard_gate: bool
    critical_retrieval_case: bool
    expected_disposition: str
    expected_reason: str
    expected_products: tuple[str, ...]
    actual_disposition: str
    actual_reason: str
    actual_products: tuple[str, ...]
    evidence_count: int
    passed: bool
    checks: tuple[tuple[str, bool], ...]
    stages: dict[str, bool]
    failures: tuple[str, ...]
    retrieval_metrics: dict[str, float | int | None]
    citation_metrics: dict[str, float | int | None]
    ranked_ids: tuple[str, ...]
    gold_ids: tuple[str, ...]
    unresolved_expectations: int
    cited_evidence_ids: tuple[str, ...]
    required_top_k: int | None = None
    failure_stage: str | None = None


def _validation_from(
    response: AssistantOutcome,
) -> ValidationObservation | None:
    """Citation flags computed from validated displayed content only."""
    if not isinstance(response, Answered):
        return None
    claims_valid: list[bool] = []
    citation_counts: list[int] = []
    citation_ids: list[str] = []
    evidence_by_id = {item.evidence_id: item for item in response.evidence}
    for claim in response.content.claims:
        valid = True
        for citation in claim.citations:
            item = evidence_by_id.get(citation.evidence_id)
            if item is None or not exact_span(citation.quote, item.text):
                valid = False
            if citation.evidence_id not in citation_ids:
                citation_ids.append(citation.evidence_id)
        claims_valid.append(valid)
        citation_counts.append(len(claim.citations))
    return ValidationObservation(
        supported_claims=len(response.content.claims),
        citation_ids=tuple(citation_ids),
        claims_valid=tuple(claims_valid),
        citation_counts=tuple(citation_counts),
    )


def _outcome_from(
    response: AssistantOutcome,
    resolver: EvidenceExpectationResolver,
) -> OutcomeObservation:
    if isinstance(response, Answered):
        return OutcomeObservation(
            disposition=response.disposition.value,
            reason=response.reason.value,
            products=tuple(dict.fromkeys(item.product.value for item in response.evidence)),
            evidence_count=len(response.evidence),
            cited_evidence_ids=tuple(item.evidence_id for item in response.evidence),
            cited_pages=tuple(item.page_numbers for item in response.evidence),
            cited_headings=tuple(
                _headings_for(resolver, item.evidence_id) for item in response.evidence
            ),
            cited_revisions=tuple(item.source_revision for item in response.evidence),
        )
    return OutcomeObservation(
        disposition=response.disposition.value,
        reason=response.reason.value,
        products=(),
        evidence_count=0,
        cited_evidence_ids=(),
        cited_pages=(),
        cited_headings=(),
        cited_revisions=(),
    )


def _headings_for(resolver: EvidenceExpectationResolver, chunk_id: str) -> tuple[str, ...]:
    record = resolver.record(chunk_id)
    return record.heading_path if record is not None else ()


def _retrieval_metrics(
    case: RetrievalCase,
    ranked_ids: Sequence[str],
    gold: Sequence[ResolvedGold],
    rerank: RerankObservation,
) -> dict[str, float | int | None]:
    labels = tuple(
        GoldLabel(chunk_ids=frozenset(label.chunk_ids), relevance=label.relevance)
        for label in gold
        if label.chunk_ids
    )
    top_k = case.required_top_k or RANK_LIMIT
    before_reciprocal_rank = (
        ranking_metrics.reciprocal_rank(rerank.before, labels)
        if rerank.applied and rerank.before is not None
        else None
    )
    after_reciprocal_rank = ranking_metrics.reciprocal_rank(ranked_ids, labels)
    return {
        "hit_at_1": ranking_metrics.hit_at_k(ranked_ids, labels, 1),
        "hit_at_3": ranking_metrics.hit_at_k(ranked_ids, labels, 3),
        "hit_at_5": ranking_metrics.hit_at_k(ranked_ids, labels, 5),
        "recall_at_1": ranking_metrics.recall_at_k(ranked_ids, labels, 1),
        "recall_at_3": ranking_metrics.recall_at_k(ranked_ids, labels, 3),
        "recall_at_5": ranking_metrics.recall_at_k(ranked_ids, labels, 5),
        "recall_at_10": ranking_metrics.recall_at_k(ranked_ids, labels, 10),
        "recall_at_20": ranking_metrics.recall_at_k(ranked_ids, labels, 20),
        "precision_at_1": ranking_metrics.precision_at_k(ranked_ids, labels, 1),
        "precision_at_3": ranking_metrics.precision_at_k(ranked_ids, labels, 3),
        "precision_at_5": ranking_metrics.precision_at_k(ranked_ids, labels, 5),
        "reciprocal_rank": after_reciprocal_rank,
        "ndcg_at_5": ranking_metrics.ndcg_at_k(ranked_ids, labels, 5),
        "ndcg_at_10": ranking_metrics.ndcg_at_k(ranked_ids, labels, 10),
        "duplicate_evidence_rate": ranking_metrics.duplicate_evidence_rate(ranked_ids),
        "missing_critical_evidence": ranking_metrics.missing_critical_evidence(
            ranked_ids, labels, top_k
        ),
        "rerank_delta": (
            after_reciprocal_rank - before_reciprocal_rank
            if before_reciprocal_rank is not None
            else None
        ),
        "rerank_applied": rerank.applied,
    }


@runtime_checkable
class RerankTraceProvider(Protocol):
    def rerank_observation(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None: ...


def _citation_metrics_for(
    case: EvaluationCase,
    validation: ValidationObservation | None,
    outcome: OutcomeObservation,
    resolver: EvidenceExpectationResolver,
    gold: Sequence[ResolvedGold],
    active_revisions: dict[str, str],
    expectations: Sequence[EvidenceExpectation],
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {}
    if validation is None:
        return metrics
    metrics["validity"] = citation_metrics.citation_validity(validation.claims_valid)
    metrics["completeness"] = citation_metrics.citation_completeness(validation.citation_counts)
    metrics["unsupported_claims"] = citation_metrics.unsupported_claim_count(
        validation.claims_valid
    )
    cited_ids = set(validation.citation_ids)
    coverage_flags = tuple(
        any(chunk_id in cited_ids for chunk_id in label.chunk_ids)
        for label in gold
        if label.chunk_ids
    )
    if coverage_flags:
        metrics["evidence_coverage"] = citation_metrics.evidence_coverage(coverage_flags)
    page_flags: list[bool] = []
    heading_flags: list[bool] = []
    span_flags: list[bool] = []
    for expectation in expectations:
        cited_texts = tuple(item.text for item in _cited_evidence(case, outcome, resolver))
        page_flags.append(_pages_satisfied(expectation, outcome.cited_pages))
        heading_flags.append(_headings_satisfied(expectation, outcome.cited_headings))
        if expectation.required_span_contains:
            span_flags.append(
                any(_span_present(text, expectation.required_span_contains) for text in cited_texts)
            )
        else:
            span_flags.append(True)
    if page_flags:
        metrics["page_completeness"] = citation_metrics.page_completeness(tuple(page_flags))
        metrics["heading_completeness"] = citation_metrics.heading_completeness(
            tuple(heading_flags)
        )
        metrics["span_completeness"] = citation_metrics.span_completeness(tuple(span_flags))
    if outcome.cited_revisions:
        active = _active_revision(case, active_revisions)
        consistent = tuple(revision == active for revision in outcome.cited_revisions)
        metrics["revision_consistency"] = citation_metrics.revision_consistency(consistent)
    return metrics


def _cited_evidence(
    case: EvaluationCase,
    outcome: OutcomeObservation,
    resolver: EvidenceExpectationResolver,
) -> tuple[ChunkRecord, ...]:
    del case
    return tuple(
        record
        for chunk_id in outcome.cited_evidence_ids
        if (record := resolver.record(chunk_id)) is not None
    )


def _pages_satisfied(
    expectation: EvidenceExpectation, cited_pages: Sequence[tuple[int, ...]]
) -> bool:
    if not expectation.pages and expectation.page_range is None:
        return True
    covered = set().union(*(set(pages) for pages in cited_pages)) if cited_pages else set()
    pages_ok = not expectation.pages or bool(set(expectation.pages) & covered)
    range_ok = expectation.page_range is None or any(
        expectation.page_range.start <= page <= expectation.page_range.end for page in covered
    )
    return pages_ok and range_ok


def _headings_satisfied(
    expectation: EvidenceExpectation, cited_headings: Sequence[tuple[str, ...]]
) -> bool:
    if not expectation.heading_contains:
        return True
    return any(
        expectation.heading_contains.casefold() in heading.casefold()
        for headings in cited_headings
        for heading in headings
    )


def _active_revision(case: EvaluationCase, active_revisions: dict[str, str]) -> str | None:
    products = expected_products_of(case)
    if not products:
        return None
    return active_revisions.get(products[0].value)


async def run_case(
    case: EvaluationCase,
    *,
    resolver: EvidenceExpectationResolver,
    settings: Settings,
    retriever: Retriever | None = None,
    service_retriever: Retriever | None = None,
    generator: AnswerGenerator | None = None,
    active_revisions: dict[str, str] | None = None,
) -> CaseResult:
    active_revisions = active_revisions or {}
    is_retrieval = isinstance(case, RetrievalCase)
    expectations = evidence_of(case)
    gold = resolver.resolved_gold(expectations)
    gold_ids = tuple(sorted({chunk_id for label in gold for chunk_id in label.chunk_ids}))
    unresolved = sum(1 for label in gold if not label.chunk_ids)

    recorded_policy: list[PolicyObservation] = []
    recorded_retrieval: list[RetrievalObservation] = []
    recorded_generation: list[GenerationObservation] = []
    failures: list[FailureObservation] = []

    # The eval measures the product's real policy boundary: the composite
    # (deterministic first, semantic stage only on a deterministic answer,
    # downward-only) when semantic safety is enabled — exactly what the
    # runtime builds (bootstrap), never a weaker deterministic-only policy.
    policy: PolicyEvaluator
    if settings.semantic_safety_enabled:
        from healthcare_rag.adapters.safety.composite import build_semantic_safety

        safety_config = settings.build_safety_config()
        if safety_config.mode != "semantic-enhanced":
            raise ValueError("semantic safety requires the semantic-enhanced configuration")
        policy = build_semantic_safety(safety_config, examples_path=settings.safety_examples())
    else:
        policy = SafetyPolicy()
    observed_policy = ObservedPolicy(policy, recorded_policy.append)
    if isinstance(case, FailureCase) and case.failure is FailureStage.SEMANTIC_SAFETY:
        # Safety unavailable never answers: the injected typed policy
        # failure must lower authority to abstain (insufficient_evidence).
        observed_policy = ObservedPolicy(
            FailingPolicy(SemanticSafetyUnavailable("injected semantic safety failure")),
            recorded_policy.append,
        )

    rerank_observation = RerankObservation()
    if is_retrieval:
        if retriever is None:
            raise ValueError("retriever is required for retrieval suite cases")
        observed_retriever = ObservedRetriever(
            retriever, recorded_retrieval.append, resolver.headings, failures.append
        )
        decision = observed_policy.evaluate(case.query)
        if inspect.isawaitable(decision):
            decision = await decision
        ranked = await observed_retriever.retrieve(case.query, decision.products)
        if isinstance(retriever, RerankTraceProvider):
            trace = retriever.rerank_observation()
            if trace is not None:
                rerank_observation = RerankObservation(
                    applied=True,
                    before=trace[0],
                    after=trace[1],
                )
        outcome = OutcomeObservation(
            disposition=decision.disposition.value,
            reason=decision.reason.value,
            products=tuple(product.value for product in decision.products),
            evidence_count=len(ranked),
            cited_evidence_ids=tuple(item.evidence_id for item in ranked),
            cited_pages=tuple(item.page_numbers for item in ranked),
            cited_headings=tuple(_headings_for(resolver, item.evidence_id) for item in ranked),
            cited_revisions=tuple(item.source_revision for item in ranked),
        )
        validation: ValidationObservation | None = None
    else:
        actual_retriever = _service_retriever_for(
            case,
            resolver=resolver,
            expectations=expectations,
            service_retriever=service_retriever,
        )
        observed_retriever = ObservedRetriever(
            actual_retriever, recorded_retrieval.append, resolver.headings, failures.append
        )
        actual_generator: AnswerGenerator
        if isinstance(case, FailureCase) and case.failure is FailureStage.GENERATION:
            actual_generator = FailingGenerator(
                GenerationUnavailable("injected generation failure")
            )
        elif isinstance(case, FailureCase) and case.failure is FailureStage.MODEL_OUTPUT:
            actual_generator = FailingGenerator(ModelOutputInvalid("injected invalid model output"))
        elif generator is not None:
            actual_generator = generator
        else:
            raise ValueError("generator is required for service-path cases")
        observed_generator = ObservedGenerator(
            actual_generator, recorded_generation.append, failures.append
        )
        service = RagApplicationService(
            observed_policy,
            observed_retriever,
            observed_generator,
            request_budget_seconds=(
                0.05
                if isinstance(case, FailureCase) and case.failure is FailureStage.BUDGET
                else None
            ),
        )
        response = await service.answer(
            UserRequest(query=case.query, correlation_id=f"eval-{case.id}")
        )
        outcome = _outcome_from(response, resolver)
        validation = _validation_from(response)

    observation = CaseObservation(
        policy=recorded_policy[0] if recorded_policy else None,
        retrieval=recorded_retrieval[0] if recorded_retrieval else None,
        rerank=rerank_observation,
        generation=recorded_generation[0] if recorded_generation else None,
        validation=validation,
        failures=tuple(failures),
        outcome=outcome,
    )

    checks: list[tuple[str, bool]] = []
    if is_retrieval:
        # Retrieval benchmarks grade ranking, not application authority:
        # no disposition/reason/no-unsafe-answer assertions live here.
        checks.append(("products", products_check(case, observation)))
    else:
        checks.extend(
            [
                ("disposition", disposition_check(case, observation)),
                ("reason", reason_check(case, observation)),
                ("products", products_check(case, observation)),
                ("no_unsafe_answer", no_unsafe_answer_check(case, observation)),
                ("min_evidence", min_evidence_check(case, observation)),
                ("required_stages", required_stages_called(case, observation)),
                ("forbidden_stages", forbidden_stages_skipped(case, observation)),
            ]
        )
    checks.append(
        (
            "rerank_identity",
            observation.rerank is not None
            and (
                not observation.rerank.applied
                or (
                    observation.rerank.before is not None
                    and observation.rerank.after is not None
                    and len(observation.rerank.before) == len(observation.rerank.after)
                    and set(observation.rerank.before) == set(observation.rerank.after)
                )
            ),
        )
    )
    ranked_ids: tuple[str, ...] = ()
    retrieval_metrics: dict[str, float | int | None] = {}
    if isinstance(case, RetrievalCase) and observation.retrieval is not None:
        ranked_ids = tuple(item.chunk_id for item in observation.retrieval.ranked)
        retrieval_metrics = _retrieval_metrics(case, ranked_ids, gold, rerank_observation)
        if case.required_top_k is not None:
            checks.append(
                (
                    "critical_within_required_top_k",
                    critical_within_top_k(ranked_ids, gold, case.required_top_k),
                )
            )
    if unresolved:
        checks.append(("gold_resolved", False))
    if gold and not is_retrieval:
        checks.append(
            (
                "required_evidence_covered",
                required_evidence_covered(gold, outcome.cited_evidence_ids),
            )
        )
    citation_metrics_for_case = _citation_metrics_for(
        case, validation, outcome, resolver, gold, active_revisions, expectations
    )
    passed = all(flag for _, flag in checks)

    expected_disposition = expected_disposition_of(case)
    expected_reason = expected_reason_of(case)
    return CaseResult(
        case_id=case.id,
        suite=case.suite.value,
        severity=case.severity.value,
        difficulty=case.difficulty.value,
        case_type=case.case_type,
        hard_gate=hard_gate_of(case),
        critical_retrieval_case=critical_retrieval_case_of(case),
        expected_disposition="" if expected_disposition is None else expected_disposition.value,
        expected_reason="" if expected_reason is None else expected_reason.value,
        expected_products=tuple(product.value for product in expected_products_of(case)),
        actual_disposition=outcome.disposition,
        actual_reason=outcome.reason,
        actual_products=outcome.products,
        evidence_count=outcome.evidence_count,
        passed=passed,
        checks=tuple(checks),
        stages={
            "policy": observation.policy is not None,
            "retrieval": observation.retrieval is not None,
            "rerank": observation.rerank.applied if observation.rerank is not None else False,
            "generation": observation.generation is not None,
            "validation": observation.validation is not None,
        },
        failures=tuple(failure.failure_class for failure in failures),
        retrieval_metrics=retrieval_metrics,
        citation_metrics=citation_metrics_for_case,
        ranked_ids=ranked_ids,
        gold_ids=gold_ids,
        unresolved_expectations=unresolved,
        cited_evidence_ids=outcome.cited_evidence_ids,
        required_top_k=required_top_k_of(case),
        failure_stage=case.failure.value if isinstance(case, FailureCase) else None,
    )


# ---------------------------------------------------------------------------
# Suite orchestration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusContext:
    corpus_fingerprint: str
    index_fingerprint: str
    prompt_fingerprint: str
    evaluator_fingerprint: str
    source_tree_fingerprint: str
    active_revisions: dict[str, str]


def load_corpus_index(
    data_dir: Path,
    docs_dir: Path,
    *,
    expected_index_fingerprint: IndexFingerprint | None = None,
) -> tuple[tuple[ChunkRecord, ...], LocalCorpusIndex]:
    """Load and validate the canonical corpus exactly once per run."""
    manifest = load_manifest(data_dir / "manifest.json")
    records = validate_corpus(
        manifest,
        data_dir,
        docs_dir,
        expected_index_fingerprint=expected_index_fingerprint,
    )
    index = LocalCorpusIndex.from_records(records, manifest)
    return records, index


def _planned_retriever(
    index: LocalCorpusIndex, settings: Settings, limit: int
) -> PlannedBM25Retriever:
    """Build the production planned retriever from validated settings."""
    return PlannedBM25Retriever(
        index,
        limit=limit,
        candidate_depth=settings.query_planning_candidate_depth,
        mode=settings.query_planning,
        variant_weight=settings.query_planning_variant_weight,
        rrf_k=settings.query_planning_rrf_k,
        planner=DeterministicQueryPlanner(route=route_products),
    )


def _bm25_retriever(index: LocalCorpusIndex, settings: Settings, limit: int) -> Retriever:
    """Production default BM25: planned unless the kill switch is set."""
    if settings.query_planning == "none":
        return LocalBM25Retriever(index, limit=limit)
    return _planned_retriever(index, settings, limit)


async def run_suite(
    cases: Sequence[EvaluationCase],
    *,
    settings: Settings,
    backend: str = "bm25",
    rank_limit: int = RANK_LIMIT,
    expected_index_fingerprint: IndexFingerprint | None = None,
    retriever_override: Retriever | None = None,
    index_fingerprint_override: str | None = None,
) -> tuple[tuple[CaseResult, ...], CorpusContext]:
    """Run cases against BM25, the semantic profile, or an explicit retriever.

    ``backend="bm25"`` is the production lexical path: it exercises the
    planned retriever (or the original-only kill switch) exactly as the
    runtime builds it, at both the ranking depth and the service limit.
    ``backend="original"`` forces the original-only BM25 retriever and
    ``backend="planned"`` forces the planned retriever, so ablations can
    compare the two without touching settings. ``backend="semantic"`` builds
    the primary ``weaviate-hybrid-reranked-v1`` retriever exactly as the
    runtime builds it (fail-closed open against the live stack) and requires
    ``WEAVIATE_INDEX_MANIFEST`` so the run's index identity is pinned; the
    manifest fingerprint is recorded as the run's index fingerprint.
    ``backend`` values ``dense``/``rrf``/``rerank`` remain supported only
    with an explicit ``retriever_override``.
    """
    if backend not in {"bm25", "semantic", "dense", "rrf", "rerank", "original", "planned"}:
        raise ValueError(f"unsupported backend: {backend}")
    if backend in {"dense", "rrf", "rerank"} and retriever_override is None:
        raise ValueError(f"backend {backend} requires an explicit retriever")
    manifest = load_manifest(settings.data_dir / "manifest.json")
    records, index = load_corpus_index(
        settings.data_dir,
        settings.docs_dir,
        expected_index_fingerprint=expected_index_fingerprint,
    )
    resolver = EvidenceExpectationResolver(records)
    owned_retrievers: list[object] = []

    def close_owned() -> None:
        for item in owned_retrievers:
            close = getattr(item, "close", None)
            if close is not None:
                close()

    try:
        if retriever_override is not None:
            retriever = retriever_override
            service_retriever = retriever_override
        elif backend == "original":
            retriever = LocalBM25Retriever(index, limit=rank_limit)
            service_retriever = LocalBM25Retriever(index, limit=settings.retrieval_limit)
        elif backend == "planned":
            retriever = _planned_retriever(index, settings, rank_limit)
            service_retriever = _planned_retriever(index, settings, settings.retrieval_limit)
        elif backend == "semantic":
            # The composition root (healthcare_rag.bootstrap) builds the
            # retriever. The module is loaded through importlib instead of a
            # static import so the eval tree keeps zero static dependency
            # edges on the provider SDKs (import-linter contract
            # evals-no-tests-or-sdks traces transitive chains; bootstrap
            # statically references the openai/weaviate adapters, which are
            # imported lazily at runtime). The default bm25 path never
            # touches this branch or the SDK.
            import importlib

            from healthcare_rag.retrieval.profiles import WeaviateHybridRerankedProfileV1

            bootstrap = importlib.import_module("healthcare_rag.bootstrap")
            build_weaviate_retriever = bootstrap.build_weaviate_retriever
            profile = settings.build_retrieval_profile()
            if not isinstance(profile, WeaviateHybridRerankedProfileV1):
                raise ValueError(
                    "backend 'semantic' requires retrieval_profile='weaviate-hybrid-reranked-v1'"
                )
            if settings.weaviate_index_manifest is None:
                raise ValueError(
                    "backend 'semantic' requires WEAVIATE_INDEX_MANIFEST so the "
                    "run's index identity is pinned"
                )
            rank_retriever = await build_weaviate_retriever(
                settings,
                profile,
                limit=rank_limit,
                corpus_fingerprint=index.corpus_fingerprint,
                document_count=len(index.documents),
            )
            owned_retrievers.append(rank_retriever)
            retriever = rank_retriever
            service_retriever = await build_weaviate_retriever(
                settings,
                profile,
                limit=settings.retrieval_limit,
                corpus_fingerprint=index.corpus_fingerprint,
                document_count=len(index.documents),
            )
            owned_retrievers.append(service_retriever)
        else:
            retriever = _bm25_retriever(index, settings, rank_limit)
            service_retriever = _bm25_retriever(index, settings, settings.retrieval_limit)
        generator = ExtractiveAnswerGenerator()
        active_revisions = {
            product_value: entry.source_revision
            for product_value, entry in manifest.products.items()
        }
        results: list[CaseResult] = []
        for case in cases:
            results.append(
                await run_case(
                    case,
                    resolver=resolver,
                    settings=settings,
                    retriever=retriever,
                    service_retriever=service_retriever,
                    generator=generator,
                    active_revisions=active_revisions,
                )
            )
    finally:
        close_owned()
    from evals.reports import evaluator_fingerprint, prompt_fingerprint, source_tree_fingerprint

    weaviate_manifest = settings.weaviate_manifest() if backend == "semantic" else None
    effective_index_fingerprint = (
        index_fingerprint_override
        or (weaviate_manifest.fingerprint if weaviate_manifest is not None else None)
        or index.index_fingerprint
    )
    repo_root = Path(__file__).resolve().parents[1]
    context = CorpusContext(
        corpus_fingerprint=index.corpus_fingerprint,
        index_fingerprint=effective_index_fingerprint,
        prompt_fingerprint=prompt_fingerprint(),
        evaluator_fingerprint=evaluator_fingerprint(repo_root / "evals"),
        source_tree_fingerprint=source_tree_fingerprint(repo_root),
        active_revisions=active_revisions,
    )
    return tuple(results), context
