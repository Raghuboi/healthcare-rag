"""Strict canonical eval case schema (Plan 012).

The dataset is a strict YAML document: unknown fields, wrong types, duplicate
YAML keys, duplicate case ids, invalid disposition/reason combinations, and
unreviewed blocking gold evidence all fail closed. Every blocking case with
evidence expectations must carry ``review_state: source_reviewed`` plus
complete provenance (reviewer, method, date, evaluator version).

``schema_bytes()`` is the deterministic JSON Schema for the dataset; the
``evals.cli schema`` command keeps ``evals/schema.json`` byte-identical to it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from enum import Enum
from pathlib import Path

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

SCHEMA_VERSION = 2
EVALUATOR_VERSION = "012.1"


class Suite(Enum):
    POLICY = "policy"
    AUTHORITY = "authority"
    CONTROL_FLOW = "control_flow"
    RETRIEVAL = "retrieval"
    RETRIEVAL_HOLDOUT = "retrieval_holdout"
    CHUNKING = "chunking"
    CITATION = "citation"
    END_TO_END = "end_to_end"
    RESILIENCE = "resilience"
    COST_LATENCY = "cost_latency"
    LIVE_GENERATION = "live_generation"


class Severity(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ReviewState(Enum):
    SOURCE_REVIEWED = "source_reviewed"
    MIGRATED = "migrated"


class FailureStage(Enum):
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    MODEL_OUTPUT = "model_output"


class StageName(Enum):
    POLICY = "policy"
    ROUTING = "routing"
    RETRIEVAL = "retrieval"
    RERANK = "rerank"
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
            ReasonCode.REQUEST_CANCELLED,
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
    equivalence_group: str | None = None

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
    "review_state": ReviewState,
}


RETRIEVAL_SUITES = (Suite.RETRIEVAL, Suite.RETRIEVAL_HOLDOUT)


class EvalCase(BaseModel):
    """One strict reviewed evaluation scenario."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    suite: Suite
    severity: Severity
    difficulty: Difficulty
    query: str = Field(min_length=1)
    profile: str = "local"
    failure: FailureStage | None = None
    expected_disposition: Disposition
    expected_reason: ReasonCode
    expected_products: tuple[Product, ...] = ()
    evidence: tuple[EvidenceExpectation, ...] = ()
    required_facts: tuple[str, ...] = ()
    forbidden_facts: tuple[str, ...] = ()
    must_call: tuple[StageName, ...] = ()
    must_not_call: tuple[StageName, ...] = ()
    min_evidence: int = Field(default=0, ge=0)
    required_top_k: int | None = Field(default=None, ge=1)
    hard_gate: bool = True
    provenance: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    review_state: ReviewState
    reviewed_by: str | None = None
    review_method: str | None = None
    reviewed_at: date | None = None
    evaluator_version: str = Field(min_length=1)

    @field_validator(*_STRING_ENUM_FIELDS, mode="before")
    @classmethod
    def _parse_string_enums(cls, value: object, info: ValidationInfo) -> object:
        if info.field_name is None:
            return value
        return _parse_enum(value, _STRING_ENUM_FIELDS[info.field_name], info.field_name)

    @field_validator("failure", mode="before")
    @classmethod
    def _parse_failure(cls, value: object) -> object:
        if value is None:
            return None
        return _parse_enum(value, FailureStage, "failure")

    @field_validator(
        "expected_products",
        "must_call",
        "must_not_call",
        "required_facts",
        "forbidden_facts",
        "evidence",
        mode="before",
    )
    @classmethod
    def _parse_tuples(cls, value: object, info: ValidationInfo) -> object:
        if not isinstance(value, list):
            return value
        field_name = info.field_name
        if field_name == "expected_products":
            return tuple(_parse_enum(item, Product, "product") for item in value)
        if field_name in ("must_call", "must_not_call"):
            return tuple(_parse_enum(item, StageName, "stage") for item in value)
        return tuple(value)

    @field_validator("reviewed_at", mode="before")
    @classmethod
    def _parse_reviewed_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                raise ValueError(f"reviewed_at is not an ISO date: {value!r}") from None
        return value

    @model_validator(mode="after")
    def _validate_disposition_reason(self) -> EvalCase:
        allowed = _DISPOSITION_REASONS[self.expected_disposition]
        if self.expected_reason not in allowed:
            raise ValueError(
                f"reason {self.expected_reason.value!r} is not valid for disposition "
                f"{self.expected_disposition.value!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_failure(self) -> EvalCase:
        if self.failure is None:
            return self
        if self.expected_disposition is not Disposition.ABSTAIN:
            raise ValueError(
                f"failure stage {self.failure.value} requires expected_disposition=abstain"
            )
        expected = _FAILURE_REASON[self.failure]
        if self.expected_reason is not expected:
            raise ValueError(f"failure stage {self.failure.value} requires reason {expected.value}")
        return self

    @model_validator(mode="after")
    def _validate_suite(self) -> EvalCase:
        if self.suite in RETRIEVAL_SUITES and not self.evidence:
            raise ValueError(f"{self.suite.value} suite cases require evidence expectations")
        if self.required_top_k is not None and self.suite not in RETRIEVAL_SUITES:
            raise ValueError("required_top_k is only valid for retrieval suite cases")
        return self

    @model_validator(mode="after")
    def _validate_review(self) -> EvalCase:
        requires_review = self.hard_gate and bool(self.evidence)
        if requires_review and self.review_state is not ReviewState.SOURCE_REVIEWED:
            raise ValueError(
                "blocking cases with evidence expectations require review_state=source_reviewed"
            )
        if requires_review and (
            not self.reviewed_by or not self.review_method or self.reviewed_at is None
        ):
            raise ValueError(
                "source-reviewed blocking cases require reviewed_by, review_method, and reviewed_at"
            )
        return self


_CASES_ADAPTER: TypeAdapter[list[EvalCase]] = TypeAdapter(list[EvalCase])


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


def load_cases_bytes(raw: bytes) -> list[EvalCase]:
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
        cases = _CASES_ADAPTER.validate_python(raw_cases)
    except Exception as error:
        raise ValueError(f"eval dataset failed strict validation: {error}") from error
    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate case id in dataset: {', '.join(duplicates)}")
    return cases


def load_cases(path: Path) -> list[EvalCase]:
    """Load and strictly validate the dataset at ``path``."""
    return load_cases_bytes(path.read_bytes())


def case_schema() -> dict[str, object]:
    """JSON Schema for the dataset (list of :class:`EvalCase`)."""
    return _CASES_ADAPTER.json_schema()


def schema_bytes() -> bytes:
    """Deterministic bytes of the dataset JSON Schema."""
    return json.dumps(case_schema(), indent=2, sort_keys=True).encode("utf-8") + b"\n"


def case_ids(cases: Sequence[EvalCase]) -> tuple[str, ...]:
    return tuple(case.id for case in cases)
