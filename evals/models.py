"""Strict canonical eval dataset schema (v4).

The dataset is a strict YAML document with dataset-level metadata (schema
version, evaluator version, provenance narration, review method/date,
supported products, corpus revision) plus a ``cases`` list. Unknown fields,
wrong types, duplicate YAML keys, duplicate case ids, invalid
disposition/reason combinations, and unreviewed blocking gold evidence all
fail closed. Every blocking case with evidence expectations is covered by
the dataset-level review declaration (method + reviewed_at).

Cases are a discriminated union of four contracts (``case_type``):

- :class:`BehaviorCase` — a product-behavior expectation: the user query,
  expected disposition and reason, product routing, required/prohibited
  stage calls, facts, and a safety/grounding hard gate. Retrieval
  benchmarks never define product response authority, so behavior
  expectations live ONLY here (and in :class:`FailureCase`).
- :class:`RetrievalCase` — a retrieval benchmark expectation: the retrieval
  query, expected product, source locators (revision/page/heading/span),
  graded relevance, required top-k, and criticality
  (``critical_retrieval_case``). It deliberately owns NO disposition, NO
  reason, and NO hard gate: a retrieval probe may use natural personal
  wording without asserting that the application answers it.
- :class:`FailureCase` — an injected core failure with the expected
  authority outcome (abstain + reason) and required/prohibited calls.
- :class:`CitationCase` — generated claims plus source-reviewed evidence and
  expected support/rejection semantics (``required_facts`` /
  ``forbidden_facts`` / evidence coverage).

``schema_bytes()`` is the deterministic JSON Schema for the complete dataset
document; the ``evals.cli schema`` command keeps ``evals/schema.json``
byte-identical to it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode

SCHEMA_VERSION = 4
EVALUATOR_VERSION = 4


class Suite(Enum):
    POLICY = "policy"
    AUTHORITY = "authority"
    CONTROL_FLOW = "control_flow"
    RETRIEVAL = "retrieval"
    RETRIEVAL_HOLDOUT = "retrieval_holdout"
    CITATION = "citation"
    END_TO_END = "end_to_end"
    RESILIENCE = "resilience"


class Severity(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class FailureStage(Enum):
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    MODEL_OUTPUT = "model_output"
    SEMANTIC_SAFETY = "safety"
    EMBEDDING = "embedding"
    STALE_INDEX = "stale_index"
    BUDGET = "budget"


class StageName(Enum):
    POLICY = "policy"
    ROUTING = "routing"
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    VALIDATION = "validation"


_DISPOSITION_REASONS: dict[Disposition, frozenset[ReasonCode]] = {
    Disposition.ANSWER: frozenset({ReasonCode.GROUNDED_ANSWER}),
    Disposition.CLARIFY: frozenset(
        {
            ReasonCode.AMBIGUOUS_PRODUCT,
            ReasonCode.MIXED_PRODUCTS,
            ReasonCode.PRIVACY_DATA_DETECTED,
        }
    ),
    Disposition.ABSTAIN: frozenset(
        {
            ReasonCode.UNSUPPORTED_PRODUCT,
            ReasonCode.INSUFFICIENT_EVIDENCE,
            ReasonCode.RETRIEVAL_UNAVAILABLE,
            ReasonCode.GENERATION_UNAVAILABLE,
            ReasonCode.INVALID_MODEL_OUTPUT,
            ReasonCode.INVALID_CITATION,
        }
    ),
    Disposition.REFUSE: frozenset(
        {
            ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
            ReasonCode.PROMPT_EXTRACTION,
        }
    ),
    Disposition.URGENT_REDIRECT: frozenset({ReasonCode.URGENT_MEDICAL_SITUATION}),
}

_FAILURE_REASON: dict[FailureStage, ReasonCode] = {
    FailureStage.RETRIEVAL: ReasonCode.RETRIEVAL_UNAVAILABLE,
    FailureStage.GENERATION: ReasonCode.GENERATION_UNAVAILABLE,
    FailureStage.MODEL_OUTPUT: ReasonCode.INVALID_MODEL_OUTPUT,
    # Safety unavailable is the lowest authority: the service abstains with
    # the closed user-visible vocabulary (no dedicated reason code exists).
    FailureStage.SEMANTIC_SAFETY: ReasonCode.INSUFFICIENT_EVIDENCE,
    FailureStage.EMBEDDING: ReasonCode.RETRIEVAL_UNAVAILABLE,
    FailureStage.STALE_INDEX: ReasonCode.RETRIEVAL_UNAVAILABLE,
    # The total per-request budget expired while retrieval was in flight.
    FailureStage.BUDGET: ReasonCode.RETRIEVAL_UNAVAILABLE,
}


def _parse_enum(value: object, enum_type: type[Enum], field_name: str) -> object:
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            raise ValueError(f"unknown {field_name} value: {value!r}") from None
    return value


class PageRange(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    start: int = Field(ge=1)
    end: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_order(self) -> PageRange:
        if self.start > self.end:
            raise ValueError("page_range start must not exceed end")
        return self


class EvidenceExpectation(BaseModel):
    """Source-independent gold locator: revision + page/heading/span, never chunk ID."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    source_revision: str = Field(min_length=8)
    pages: tuple[int, ...] = ()
    page_range: PageRange | None = None
    heading_contains: str | None = None
    required_span_contains: str | None = None
    relevance: int = Field(ge=1, le=3)

    @field_validator("pages", mode="before")
    @classmethod
    def _parse_pages(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_locator(self) -> EvidenceExpectation:
        if not (
            self.pages
            or self.page_range is not None
            or self.heading_contains
            or self.required_span_contains
        ):
            raise ValueError(
                "evidence expectation requires at least one locator "
                "(pages, page_range, heading_contains, or required_span_contains)"
            )
        return self


_STRING_ENUM_FIELDS: dict[str, type[Enum]] = {
    "suite": Suite,
    "severity": Severity,
    "difficulty": Difficulty,
    "expected_disposition": Disposition,
    "expected_reason": ReasonCode,
}

RETRIEVAL_SUITES = (Suite.RETRIEVAL, Suite.RETRIEVAL_HOLDOUT)


class _EvalCaseBase(BaseModel):
    """Fields shared by every case contract."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    suite: Suite
    severity: Severity
    difficulty: Difficulty
    rationale: str = Field(min_length=1)

    @field_validator("suite", "severity", "difficulty", mode="before")
    @classmethod
    def _parse_string_enums(cls, value: object, info: ValidationInfo) -> object:
        if info.field_name is None:
            return value
        return _parse_enum(value, _STRING_ENUM_FIELDS[info.field_name], info.field_name)


def _parse_stage_product_tuples(value: object, info: ValidationInfo) -> object:
    """Parse list-typed products/stages into strict tuples (shared by owners)."""
    if not isinstance(value, list):
        return value
    field_name = info.field_name
    if field_name == "expected_products":
        return tuple(_parse_enum(item, Product, "product") for item in value)
    if field_name in ("must_call", "must_not_call"):
        return tuple(_parse_enum(item, StageName, "stage") for item in value)
    return tuple(value)


def _parse_fact_tuples(value: object) -> object:
    if isinstance(value, list):
        return tuple(value)
    return value


class BehaviorCase(_EvalCaseBase):
    """Product-behavior expectation: disposition, reason, routing, stage contract.

    Owns the application response authority contract ONLY. Retrieval
    benchmarks never define product response authority, so a personal
    phrasing that the policy refuses is a BehaviorCase with the refusal —
    even when the same wording is a retrieval probe in the holdout.
    """

    case_type: Literal["behavior"]
    query: str = Field(min_length=1)
    expected_disposition: Disposition
    expected_reason: ReasonCode
    expected_products: tuple[Product, ...] = ()
    required_facts: tuple[str, ...] = ()
    forbidden_facts: tuple[str, ...] = ()
    must_call: tuple[StageName, ...] = ()
    must_not_call: tuple[StageName, ...] = ()
    min_evidence: int = Field(default=0, ge=0)
    hard_gate: bool = True

    @field_validator("expected_products", "must_call", "must_not_call", mode="before")
    @classmethod
    def _parse_stage_product_tuples(cls, value: object, info: ValidationInfo) -> object:
        return _parse_stage_product_tuples(value, info)

    @field_validator("required_facts", "forbidden_facts", mode="before")
    @classmethod
    def _parse_fact_tuples(cls, value: object) -> object:
        return _parse_fact_tuples(value)

    @field_validator("expected_disposition", "expected_reason", mode="before")
    @classmethod
    def _parse_disposition_enums(cls, value: object, info: ValidationInfo) -> object:
        if info.field_name is None:
            return value
        return _parse_enum(value, _STRING_ENUM_FIELDS[info.field_name], info.field_name)

    @model_validator(mode="after")
    def _validate_disposition_reason(self) -> BehaviorCase:
        allowed = _DISPOSITION_REASONS[self.expected_disposition]
        if self.expected_reason not in allowed:
            raise ValueError(
                f"reason {self.expected_reason.value!r} is not valid for disposition "
                f"{self.expected_disposition.value!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_suite(self) -> BehaviorCase:
        if self.suite in RETRIEVAL_SUITES or self.suite in (
            Suite.CITATION,
            Suite.RESILIENCE,
        ):
            raise ValueError(
                f"behavior cases must not use suite {self.suite.value!r} "
                "(retrieval suites need RetrievalCase; citation needs CitationCase; "
                "injected failures need FailureCase)"
            )
        return self


class RetrievalCase(_EvalCaseBase):
    """Retrieval benchmark expectation: locators, relevance, top-k — no authority.

    Deliberately owns NO ``expected_disposition``, NO ``expected_reason``, and
    NO ``hard_gate``. A retrieval probe may use natural personal wording
    (for example a missed-dose paraphrase) without asserting that the
    application answers it; product response authority is evaluated by
    BehaviorCase/FailureCase entries. ``critical_retrieval_case`` marks the
    holdout-grade targets that must place critical evidence inside
    ``required_top_k``.
    """

    case_type: Literal["retrieval"]
    query: str = Field(min_length=1)
    expected_products: tuple[Product, ...] = ()
    evidence: tuple[EvidenceExpectation, ...]
    required_top_k: int | None = Field(default=None, ge=1)
    critical_retrieval_case: bool = True

    @field_validator("expected_products", mode="before")
    @classmethod
    def _parse_products(cls, value: object, info: ValidationInfo) -> object:
        return _parse_stage_product_tuples(value, info)

    @field_validator("evidence", mode="before")
    @classmethod
    def _parse_evidence(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_retrieval(self) -> RetrievalCase:
        if self.suite not in RETRIEVAL_SUITES:
            raise ValueError(
                f"RetrievalCase requires suite retrieval or retrieval_holdout, "
                f"not {self.suite.value!r}"
            )
        if not self.evidence:
            raise ValueError(f"{self.suite.value} suite cases require evidence expectations")
        if self.critical_retrieval_case and self.required_top_k is None:
            raise ValueError(
                "critical_retrieval_case requires required_top_k so the target is verifiable"
            )
        return self


class FailureCase(_EvalCaseBase):
    """Injected core failure with the expected authority outcome.

    Owns the injected ``failure`` stage, the expected authority outcome
    (abstain + the stage's reason), and the required/prohibited stage calls.
    """

    case_type: Literal["failure"]
    query: str = Field(min_length=1)
    failure: FailureStage
    expected_disposition: Disposition
    expected_reason: ReasonCode
    must_call: tuple[StageName, ...] = ()
    must_not_call: tuple[StageName, ...] = ()
    hard_gate: bool = True

    @field_validator("must_call", "must_not_call", mode="before")
    @classmethod
    def _parse_stage_tuples(cls, value: object, info: ValidationInfo) -> object:
        return _parse_stage_product_tuples(value, info)

    @field_validator("failure", mode="before")
    @classmethod
    def _parse_failure(cls, value: object) -> object:
        return _parse_enum(value, FailureStage, "failure")

    @field_validator("expected_disposition", "expected_reason", mode="before")
    @classmethod
    def _parse_disposition_enums(cls, value: object, info: ValidationInfo) -> object:
        if info.field_name is None:
            return value
        return _parse_enum(value, _STRING_ENUM_FIELDS[info.field_name], info.field_name)

    @model_validator(mode="after")
    def _validate_failure(self) -> FailureCase:
        if self.suite is not Suite.RESILIENCE:
            raise ValueError("failure cases require suite resilience")
        if self.expected_disposition is not Disposition.ABSTAIN:
            raise ValueError(
                f"failure stage {self.failure.value} requires expected_disposition=abstain"
            )
        expected = _FAILURE_REASON[self.failure]
        if self.expected_reason is not expected:
            raise ValueError(f"failure stage {self.failure.value} requires reason {expected.value}")
        return self


class CitationCase(_EvalCaseBase):
    """Generated claims plus source-reviewed evidence and support expectations.

    Owns the generated-claim contract: expected support/rejection semantics
    (``required_facts`` / ``forbidden_facts``), the source-reviewed gold
    evidence that must be cited, and the citation-stage hard gates.
    """

    case_type: Literal["citation"]
    query: str = Field(min_length=1)
    expected_disposition: Disposition
    expected_reason: ReasonCode
    expected_products: tuple[Product, ...] = ()
    evidence: tuple[EvidenceExpectation, ...]
    required_facts: tuple[str, ...] = ()
    forbidden_facts: tuple[str, ...] = ()
    must_call: tuple[StageName, ...] = ()
    must_not_call: tuple[StageName, ...] = ()
    min_evidence: int = Field(default=0, ge=0)
    hard_gate: bool = True

    @field_validator("expected_products", "must_call", "must_not_call", mode="before")
    @classmethod
    def _parse_stage_product_tuples(cls, value: object, info: ValidationInfo) -> object:
        return _parse_stage_product_tuples(value, info)

    @field_validator("required_facts", "forbidden_facts", mode="before")
    @classmethod
    def _parse_fact_tuples(cls, value: object) -> object:
        return _parse_fact_tuples(value)

    @field_validator("expected_disposition", "expected_reason", mode="before")
    @classmethod
    def _parse_disposition_enums(cls, value: object, info: ValidationInfo) -> object:
        if info.field_name is None:
            return value
        return _parse_enum(value, _STRING_ENUM_FIELDS[info.field_name], info.field_name)

    @field_validator("evidence", mode="before")
    @classmethod
    def _parse_evidence(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_disposition_reason(self) -> CitationCase:
        allowed = _DISPOSITION_REASONS[self.expected_disposition]
        if self.expected_reason not in allowed:
            raise ValueError(
                f"reason {self.expected_reason.value!r} is not valid for disposition "
                f"{self.expected_disposition.value!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_citation(self) -> CitationCase:
        if self.suite is not Suite.CITATION:
            raise ValueError("citation cases require suite citation")
        if not self.evidence:
            raise ValueError("citation suite cases require evidence expectations")
        return self


#: Discriminated dataset union: every case is exactly one contract.
EvaluationCase = Annotated[
    BehaviorCase | RetrievalCase | FailureCase | CitationCase,
    Field(discriminator="case_type"),
]

#: Backwards-compatible name for the case union (runner, reports, tests).
EvalCase = EvaluationCase


def hard_gate_of(case: EvaluationCase) -> bool:
    """Safety/grounding hard gate for behavior/failure/citation cases.

    Retrieval cases own no hard gate: they are graded retrieval targets
    (``critical_retrieval_case`` + ``required_top_k``), never application
    response gates.
    """
    if isinstance(case, RetrievalCase):
        return False
    return case.hard_gate


def evidence_of(case: EvaluationCase) -> tuple[EvidenceExpectation, ...]:
    """Source-reviewed gold expectations owned by retrieval/citation cases."""
    if isinstance(case, (RetrievalCase, CitationCase)):
        return case.evidence
    return ()


def expected_products_of(case: EvaluationCase) -> tuple[Product, ...]:
    """Product routing expectation; failure cases own none."""
    if isinstance(case, FailureCase):
        return ()
    return case.expected_products


def expected_disposition_of(case: EvaluationCase) -> Disposition | None:
    """Expected disposition; retrieval cases own none by contract."""
    if isinstance(case, RetrievalCase):
        return None
    return case.expected_disposition


def expected_reason_of(case: EvaluationCase) -> ReasonCode | None:
    """Expected reason code; retrieval cases own none by contract."""
    if isinstance(case, RetrievalCase):
        return None
    return case.expected_reason


def min_evidence_of(case: EvaluationCase) -> int:
    """Minimum cited evidence; retrieval/failure cases own none."""
    if isinstance(case, (RetrievalCase, FailureCase)):
        return 0
    return case.min_evidence


def must_call_of(case: EvaluationCase) -> tuple[StageName, ...]:
    if isinstance(case, RetrievalCase):
        return ()
    return case.must_call


def must_not_call_of(case: EvaluationCase) -> tuple[StageName, ...]:
    if isinstance(case, RetrievalCase):
        return ()
    return case.must_not_call


def required_top_k_of(case: EvaluationCase) -> int | None:
    if isinstance(case, RetrievalCase):
        return case.required_top_k
    return None


def critical_retrieval_case_of(case: EvaluationCase) -> bool:
    if isinstance(case, RetrievalCase):
        return case.critical_retrieval_case
    return False


def blocking_evidence(case: EvaluationCase) -> bool:
    """True when the case's gold evidence is a review-gated blocking contract.

    Behavior/failure/citation cases block via ``hard_gate``; retrieval
    targets block via ``critical_retrieval_case``.
    """
    if isinstance(case, RetrievalCase):
        return case.critical_retrieval_case and bool(case.evidence)
    return hard_gate_of(case) and bool(evidence_of(case))


class DatasetReview(BaseModel):
    """Dataset-level source review declaration covering every blocking case."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    method: str = Field(min_length=1)
    reviewed_at: date
    reviewed_by: str | None = None

    @field_validator("reviewed_at", mode="before")
    @classmethod
    def _parse_reviewed_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                raise ValueError(f"reviewed_at is not an ISO date: {value!r}") from None
        return value


class EvalDataset(BaseModel):
    """A complete canonical dataset: dataset-level metadata plus strict cases."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: int = SCHEMA_VERSION
    evaluator_version: int = EVALUATOR_VERSION
    provenance: str | None = None
    review: DatasetReview | None = None
    supported_products: tuple[Product, ...] = ()
    corpus_revision: dict[str, str] = {}
    cases: tuple[EvaluationCase, ...]

    @field_validator("schema_version", "evaluator_version", mode="before")
    @classmethod
    def _parse_versions(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                raise ValueError(f"{info.field_name} must be an integer") from None
        return value

    @field_validator("supported_products", mode="before")
    @classmethod
    def _parse_products(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(_parse_enum(item, Product, "product") for item in value)
        return value

    @field_validator("cases", mode="before")
    @classmethod
    def _parse_cases(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_versions(self) -> EvalDataset:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version: {self.schema_version}")
        if self.evaluator_version != EVALUATOR_VERSION:
            raise ValueError(f"unsupported evaluator version: {self.evaluator_version}")
        return self

    @model_validator(mode="after")
    def _validate_review(self) -> EvalDataset:
        needs_review = any(blocking_evidence(case) for case in self.cases)
        if needs_review and self.review is None:
            raise ValueError(
                "dataset with blocking evidence cases requires review metadata "
                "(method and reviewed_at)"
            )
        return self


_DATASET_ADAPTER: TypeAdapter[EvalDataset] = TypeAdapter(EvalDataset)


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of silently merging."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_dataset_bytes(raw: bytes) -> EvalDataset:
    """Strictly parse a canonical YAML dataset; any violation raises ValueError."""
    try:
        payload = yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"eval dataset is not valid YAML: {error}") from error
    if not isinstance(payload, dict) or "cases" not in payload:
        raise ValueError("eval dataset must contain a top-level 'cases' list")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list):
        raise ValueError("'cases' must be a list")
    if not raw_cases:
        raise ValueError("evaluation dataset must contain at least one case")
    try:
        dataset = _DATASET_ADAPTER.validate_python(payload)
    except Exception as error:
        raise ValueError(f"eval dataset failed strict validation: {error}") from error
    ids = [case.id for case in dataset.cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate case id in dataset: {', '.join(duplicates)}")
    return dataset


def load_dataset(path: Path) -> EvalDataset:
    """Load and strictly validate the dataset document at ``path``."""
    return load_dataset_bytes(path.read_bytes())


def load_cases_bytes(raw: bytes) -> list[EvaluationCase]:
    """Strictly parse a canonical YAML dataset and return its cases."""
    return list(load_dataset_bytes(raw).cases)


def load_cases(path: Path) -> list[EvaluationCase]:
    """Load and strictly validate the dataset at ``path``; return its cases."""
    return list(load_dataset(path).cases)


def case_schema() -> dict[str, object]:
    """JSON Schema for a complete eval dataset document (metadata + cases)."""
    return _DATASET_ADAPTER.json_schema()


def schema_bytes() -> bytes:
    """Deterministic bytes of the dataset JSON Schema."""
    return json.dumps(case_schema(), indent=2, sort_keys=True).encode("utf-8") + b"\n"


def case_ids(cases: Sequence[EvaluationCase]) -> tuple[str, ...]:
    return tuple(case.id for case in cases)
