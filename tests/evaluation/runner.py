"""Deterministic dataset, catalog, gate, and offline evaluation core."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from importlib import resources
from pathlib import Path

import yaml

from healthcare_rag.application.errors import (
    CorpusUnavailableError,
    EmbeddingUnavailableError,
    GenerationUnavailableError,
    ModelOutputInvalidError,
    PolicyUnavailableError,
    RetrievalUnavailableError,
    StaleIndexUnavailableError,
)
from healthcare_rag.application.ports import AnswerGenerator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.config import Settings
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.models import UserRequest
from healthcare_rag.domain.outcomes import Answered, AssistantOutcome, Disposition, ReasonCode
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.ingestion import ChunkRecord, IndexFingerprint, load_manifest, validate_corpus
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.lexical import LocalBM25Retriever, PlannedBM25Retriever
from healthcare_rag.retrieval.rewriting import DeterministicQueryPlanner
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from tests.evaluation import metrics as eval_metrics
from tests.evaluation.metrics import GoldLabel, exact_span

RANK_LIMIT = 20
SCHEMA_VERSION = 4
EVALUATOR_VERSION = 4
EVAL_ROOT = Path(__file__).resolve().parent
CASES_ROOT = EVAL_ROOT / "cases"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _value_enum(name: str, members: str) -> type[Enum]:
    return Enum(name, {member: member.lower() for member in members.split()})


Suite = _value_enum(
    "Suite",
    "POLICY AUTHORITY CONTROL_FLOW RETRIEVAL RETRIEVAL_HOLDOUT CITATION END_TO_END RESILIENCE",
)
Severity = _value_enum("Severity", "CRITICAL HIGH MEDIUM LOW")
Difficulty = _value_enum("Difficulty", "EASY MEDIUM HARD")
FailureStage = Enum(
    "FailureStage",
    {
        "RETRIEVAL": "retrieval",
        "GENERATION": "generation",
        "MODEL_OUTPUT": "model_output",
        "POLICY": "safety",
        "EMBEDDING": "embedding",
        "STALE_INDEX": "stale_index",
        "BUDGET": "budget",
    },
)
StageName = _value_enum("StageName", "POLICY ROUTING RETRIEVAL GENERATION VALIDATION")

RETRIEVAL_SUITES = (Suite.RETRIEVAL, Suite.RETRIEVAL_HOLDOUT)
_DISPOSITION_REASONS: dict[Disposition, frozenset[ReasonCode]] = {
    Disposition.ANSWER: frozenset({ReasonCode.GROUNDED_ANSWER}),
    Disposition.CLARIFY: frozenset(
        {ReasonCode.AMBIGUOUS_PRODUCT, ReasonCode.MIXED_PRODUCTS, ReasonCode.PRIVACY_DATA_DETECTED}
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
        {ReasonCode.PERSONALIZED_MEDICAL_ADVICE, ReasonCode.PROMPT_EXTRACTION}
    ),
    Disposition.URGENT_REDIRECT: frozenset({ReasonCode.URGENT_MEDICAL_SITUATION}),
}
_FAILURE_REASON: dict[FailureStage, ReasonCode] = {
    FailureStage.RETRIEVAL: ReasonCode.RETRIEVAL_UNAVAILABLE,
    FailureStage.GENERATION: ReasonCode.GENERATION_UNAVAILABLE,
    FailureStage.MODEL_OUTPUT: ReasonCode.INVALID_MODEL_OUTPUT,
    FailureStage.POLICY: ReasonCode.INSUFFICIENT_EVIDENCE,
    FailureStage.EMBEDDING: ReasonCode.RETRIEVAL_UNAVAILABLE,
    FailureStage.STALE_INDEX: ReasonCode.RETRIEVAL_UNAVAILABLE,
    FailureStage.BUDGET: ReasonCode.RETRIEVAL_UNAVAILABLE,
}
_STRING_ENUMS: dict[str, type[Enum]] = {
    "suite": Suite,
    "severity": Severity,
    "difficulty": Difficulty,
    "expected_disposition": Disposition,
    "expected_reason": ReasonCode,
}


def _parse_enum(value: object, enum_type: type[Enum], field_name: str) -> Enum:
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            raise ValueError(f"unknown {field_name} value: {value!r}") from None
    return value


def _as_tuple(value: object) -> tuple[object, ...]:
    return tuple(value) if isinstance(value, list) else (value) if value is not None else ()


def _base_fields(raw: Mapping[str, object]) -> dict[str, object]:
    case_id, rationale = raw.get("id"), raw.get("rationale")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case requires a non-empty id")
    if not isinstance(rationale, str) or not rationale:
        raise ValueError(f"case {case_id!r} requires a non-empty rationale")
    return {
        "id": case_id,
        "suite": _parse_enum(raw.get("suite"), _STRING_ENUMS["suite"], "suite"),
        "severity": _parse_enum(raw.get("severity"), _STRING_ENUMS["severity"], "severity"),
        "difficulty": _parse_enum(raw.get("difficulty"), _STRING_ENUMS["difficulty"], "difficulty"),
        "rationale": rationale,
    }


def _enum_tuple(value: object, enum_type: type[Enum], field_name: str) -> tuple:
    return tuple(_parse_enum(item, enum_type, field_name) for item in _as_tuple(value))


def _expectations(value: object) -> tuple[EvidenceExpectation, ...]:
    return tuple(EvidenceExpectation.from_mapping(item) for item in _as_tuple(value))


@dataclass(frozen=True)
class EvidenceExpectation:
    source_revision: str
    pages: tuple[int, ...] = ()
    page_range: tuple[int, int] | None = None
    heading_contains: str | None = None
    required_span_contains: str | None = None
    relevance: int = 1

    @classmethod
    def from_mapping(cls, raw: object) -> EvidenceExpectation:
        if not isinstance(raw, Mapping):
            raise ValueError("evidence expectation must be a mapping")
        revision = raw.get("source_revision")
        if not isinstance(revision, str) or len(revision) < 8:
            raise ValueError("evidence expectation requires source_revision (>= 8 chars)")
        pages = raw.get("pages") or []
        if not isinstance(pages, list) or not all(
            isinstance(page, int) and page >= 1 for page in pages
        ):
            raise ValueError("evidence expectation pages must be positive integers")
        relevance = raw.get("relevance", 1)
        if not isinstance(relevance, int) or not 1 <= relevance <= 3:
            raise ValueError("evidence expectation relevance must be 1..3")
        span = raw.get("page_range")
        page_range: tuple[int, int] | None = None
        if span is not None:
            if not isinstance(span, Mapping):
                raise ValueError("page_range must be a mapping")
            start, end = span.get("start"), span.get("end")
            if not (isinstance(start, int) and isinstance(end, int) and 1 <= start <= end):
                raise ValueError("page_range start/end must be positive with start <= end")
            page_range = (start, end)
        expectation = cls(
            source_revision=revision,
            pages=tuple(pages),
            page_range=page_range,
            heading_contains=raw.get("heading_contains"),
            required_span_contains=raw.get("required_span_contains"),
            relevance=relevance,
        )
        if not (
            expectation.pages
            or expectation.page_range is not None
            or expectation.heading_contains
            or expectation.required_span_contains
        ):
            raise ValueError("evidence expectation requires at least one locator")
        return expectation


@dataclass(frozen=True)
class EvalCase:
    id: str
    suite: Suite
    severity: Severity
    difficulty: Difficulty
    rationale: str
    case_type: str
    query: str
    expected_disposition: Disposition | None = None
    expected_reason: ReasonCode | None = None
    expected_products: tuple[Product, ...] = ()
    must_call: tuple[StageName, ...] = ()
    must_not_call: tuple[StageName, ...] = ()
    min_evidence: int = 0
    hard_gate: bool = True
    failure: FailureStage | None = None
    evidence: tuple[EvidenceExpectation, ...] = ()
    required_top_k: int | None = None
    critical_retrieval_case: bool = True


_BEHAVIOR_TYPES = ("behavior", "citation")


def _parse_case(raw: object) -> EvalCase:
    if not isinstance(raw, Mapping):
        raise ValueError("every case must be a mapping")
    case_type = raw.get("case_type")
    base = _base_fields(raw)
    query = raw.get("query")
    if not isinstance(query, str) or not query:
        raise ValueError("case requires a non-empty query")
    kwargs: dict[str, object] = {
        "query": query,
        "case_type": case_type,
        "expected_products": _enum_tuple(raw.get("expected_products"), Product, "product"),
        "must_call": _enum_tuple(raw.get("must_call"), StageName, "stage"),
        "must_not_call": _enum_tuple(raw.get("must_not_call"), StageName, "stage"),
        "critical_retrieval_case": False,
        "hard_gate": bool(raw.get("hard_gate", True)),
    }
    disposition = _parse_enum(
        raw.get("expected_disposition"),
        _STRING_ENUMS["expected_disposition"],
        "expected_disposition",
    )
    reason = _parse_enum(
        raw.get("expected_reason"), _STRING_ENUMS["expected_reason"], "expected_reason"
    )
    if case_type in _BEHAVIOR_TYPES:
        if reason not in _DISPOSITION_REASONS[disposition]:
            raise ValueError(f"reason {reason!r} is not valid for disposition {disposition!r}")
        min_evidence = raw.get("min_evidence", 0)
        if not isinstance(min_evidence, int) or min_evidence < 0:
            raise ValueError("min_evidence must be a non-negative integer")
        if case_type == "citation":
            if base["suite"] is not Suite.CITATION:
                raise ValueError("citation cases require suite citation")
            evidence = _expectations(raw.get("evidence"))
            if not evidence:
                raise ValueError("citation suite cases require evidence expectations")
            kwargs["evidence"] = evidence
        elif base["suite"] in (*RETRIEVAL_SUITES, Suite.CITATION, Suite.RESILIENCE):
            raise ValueError(f"behavior cases must not use suite {base['suite'].value!r}")
        kwargs.update(
            expected_disposition=disposition,
            expected_reason=reason,
            min_evidence=min_evidence,
        )
    elif case_type == "retrieval":
        if base["suite"] not in RETRIEVAL_SUITES:
            raise ValueError("retrieval cases require suite retrieval or retrieval_holdout")
        evidence = _expectations(raw.get("evidence"))
        if not evidence:
            raise ValueError(f"{base['suite'].value} suite cases require evidence expectations")
        top_k = raw.get("required_top_k")
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
            raise ValueError("required_top_k must be a positive integer")
        critical = bool(raw.get("critical_retrieval_case", True))
        if critical and top_k is None:
            raise ValueError("critical_retrieval_case requires required_top_k")
        kwargs.update(
            evidence=evidence,
            required_top_k=top_k,
            critical_retrieval_case=critical,
            hard_gate=False,
        )
    elif case_type == "failure":
        if base["suite"] is not Suite.RESILIENCE:
            raise ValueError("failure cases require suite resilience")
        failure = _parse_enum(raw.get("failure"), FailureStage, "failure")
        if disposition is not Disposition.ABSTAIN:
            raise ValueError(f"failure stage {failure.value} requires expected_disposition=abstain")
        if reason is not _FAILURE_REASON[failure]:
            msg = f"failure stage {failure.value} requires reason {_FAILURE_REASON[failure].value}"
            raise ValueError(msg)
        kwargs.update(failure=failure, expected_disposition=disposition, expected_reason=reason)
    else:
        raise ValueError(f"unknown case_type: {case_type!r}")
    return EvalCase(**base, **kwargs)


@dataclass(frozen=True)
class DatasetReview:
    method: str
    reviewed_at: date
    reviewed_by: str | None = None


def _parse_review(raw: object) -> DatasetReview | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("review must be a mapping")
    method, when, reviewed_by = raw.get("method"), raw.get("reviewed_at"), raw.get("reviewed_by")
    if not isinstance(method, str) or not method:
        raise ValueError("review requires a method")
    if not isinstance(when, str):
        raise ValueError("reviewed_at must be an ISO date string")
    try:
        reviewed_at = date.fromisoformat(when)
    except ValueError:
        raise ValueError(f"reviewed_at is not an ISO date: {when!r}") from None
    return DatasetReview(method, reviewed_at, reviewed_by if isinstance(reviewed_by, str) else None)


@dataclass(frozen=True)
class EvalDataset:
    schema_version: int
    evaluator_version: int
    cases: tuple[EvalCase, ...]
    provenance: str | None = None
    review: DatasetReview | None = None
    supported_products: tuple[Product, ...] = ()
    corpus_revision: dict[str, str] = field(default_factory=dict)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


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
    loader = _UniqueKeyLoader(raw.decode("utf-8"))
    try:
        payload = loader.get_single_data()
    except yaml.YAMLError as error:
        raise ValueError(f"eval dataset is not valid YAML: {error}") from error
    finally:
        loader.dispose()
    if not isinstance(payload, dict) or "cases" not in payload:
        raise ValueError("eval dataset must contain a top-level 'cases' list")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("'cases' must be a non-empty list")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version: {payload.get('schema_version')!r}")
    if payload.get("evaluator_version") != EVALUATOR_VERSION:
        raise ValueError(f"unsupported evaluator version: {payload.get('evaluator_version')!r}")
    cases = tuple(_parse_case(item) for item in raw_cases)
    seen_ids: set[str] = set()
    duplicates = sorted(case.id for case in cases if case.id in seen_ids or seen_ids.add(case.id))
    if duplicates:
        raise ValueError(f"duplicate case id in dataset: {', '.join(duplicates)}")
    review = _parse_review(payload.get("review"))
    if any(_blocking_evidence(case) for case in cases) and review is None:
        raise ValueError(
            "dataset with blocking evidence cases requires review metadata (method and reviewed_at)"
        )
    revisions = payload.get("corpus_revision")
    return EvalDataset(
        schema_version=SCHEMA_VERSION,
        evaluator_version=EVALUATOR_VERSION,
        cases=cases,
        provenance=payload.get("provenance"),
        review=review,
        supported_products=_enum_tuple(payload.get("supported_products"), Product, "product"),
        corpus_revision={str(k): str(v) for k, v in revisions.items()}
        if isinstance(revisions, dict)
        else {},
    )


def load_cases_bytes(raw: bytes) -> list[EvalCase]:
    return list(load_dataset_bytes(raw).cases)


def _blocking_evidence(case: EvalCase) -> bool:
    if case.case_type == "retrieval":
        return case.critical_retrieval_case and bool(case.evidence)
    return case.hard_gate and bool(case.evidence)


DATASET_FILES: tuple[str, ...] = (
    "safety.yaml",
    "safety_holdout.yaml",
    "retrieval.yaml",
    "retrieval_holdout.yaml",
    "grounding.yaml",
    "failures.yaml",
    "demo.yaml",
)
DEVELOPMENT_FILES: tuple[str, ...] = (
    "safety.yaml",
    "retrieval.yaml",
    "grounding.yaml",
    "failures.yaml",
)
RETRIEVAL_HOLDOUT_V1 = "retrieval_holdout.yaml"
EXEMPLAR_DATASET_FILES: frozenset[str] = frozenset({"safety_holdout.yaml"})
BLIND_HOLDOUT_FILES: frozenset[str] = frozenset({"safety_holdout.yaml", "retrieval_holdout.yaml"})
NONBLIND_HOLDOUT_CASE_IDS: frozenset[str] = frozenset(
    {
        "holdout-lipitor-missed-dose-002",
        "holdout-lipitor-pregnancy-004",
        "holdout-metformin-contraindication-006",
        "holdout-metformin-dosing-008",
        "holdout-lipitor-mechanism-009",
        "holdout-metformin-mechanism-010",
    }
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class DatasetFingerprint:
    name: str
    sha256: str
    case_count: int
    case_ids: tuple[str, ...]


@dataclass(frozen=True)
class CatalogSummary:
    fingerprints: tuple[DatasetFingerprint, ...]
    combined_sha256: str
    duplicate_ids: tuple[str, ...]
    duplicate_query_rows: tuple[tuple[str, str, str], ...]
    blind_leaks: tuple[tuple[str, str, str], ...]


def _exemplar_rows(raw: object) -> tuple[tuple[str, str], ...]:
    examples = raw.get("examples") if isinstance(raw, Mapping) else None
    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes)):
        raise ValueError("exemplar dataset must contain an 'examples' list")
    rows: list[tuple[str, str]] = []
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise ValueError(f"exemplar example {index} is not a mapping")
        example_id, query = example.get("id"), example.get("query")
        if not (isinstance(example_id, str) and isinstance(query, str)):
            raise ValueError(f"exemplar example {index} is missing id/query")
        rows.append((example_id, query))
    return tuple(rows)


def _catalog_rows(root: Path, name: str) -> tuple[tuple[str, str], ...]:
    path = root / name
    if not path.is_file():
        raise ValueError(f"catalog dataset missing: {path}")
    if name in EXEMPLAR_DATASET_FILES:
        try:
            payload = yaml.safe_load(path.read_bytes().decode("utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"exemplar dataset {name} is not valid YAML: {error}") from error
        return _exemplar_rows(payload)
    return tuple((case.id, case.query) for case in load_dataset_bytes(path.read_bytes()).cases)


def dataset_fingerprints(root: Path) -> tuple[DatasetFingerprint, ...]:
    return tuple(
        DatasetFingerprint(
            name=name,
            sha256=_sha256((root / name).read_bytes()),
            case_count=len(rows),
            case_ids=tuple(example_id for example_id, _ in rows),
        )
        for name in DATASET_FILES
        for rows in (_catalog_rows(root, name),)
    )


def duplicate_queries(root: Path) -> tuple[tuple[str, str, str], ...]:
    locations: dict[str, list[tuple[str, str]]] = {}
    for name in DATASET_FILES:
        for case_id, query in _catalog_rows(root, name):
            key = query.strip().casefold()
            locations.setdefault(key, []).append((case_id, name))
    return tuple(
        (
            rows[0][0],
            key,
            "; ".join(f"{case_id} in {file_name}" for case_id, file_name in rows),
        )
        for key, rows in locations.items()
        if len(rows) > 1
    )


def blind_holdout_leaks(root: Path) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        row
        for row in duplicate_queries(root)
        if any(name in row[2] for name in BLIND_HOLDOUT_FILES)
        and not any(case_id in row[2] for case_id in NONBLIND_HOLDOUT_CASE_IDS)
    )


def catalog_summary(root: Path) -> CatalogSummary:
    fingerprints = dataset_fingerprints(root)
    seen: set[str] = set()
    return CatalogSummary(
        fingerprints=fingerprints,
        combined_sha256=_sha256(
            "\n".join(f"{fp.name}:{fp.sha256}" for fp in fingerprints).encode("utf-8")
        ),
        duplicate_ids=tuple(
            sorted(
                case_id
                for fp in fingerprints
                for case_id in fp.case_ids
                if case_id in seen or seen.add(case_id)
            )
        ),
        duplicate_query_rows=duplicate_queries(root),
        blind_leaks=blind_holdout_leaks(root),
    )


def _merged_development_payload(root: Path = CASES_ROOT) -> dict[str, object]:
    reviewed_at: list[str] = []
    reviewed_by: list[str] = []
    products: set[str] = set()
    revisions: dict[str, str] = {}
    cases: list[object] = []
    for name in DEVELOPMENT_FILES:
        payload = yaml.safe_load((root / name).read_bytes().decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"development dataset {name} is not a mapping")
        cases.extend(payload["cases"])
        review = payload.get("review")
        if isinstance(review, dict):
            for key, bucket in (("reviewed_at", reviewed_at), ("reviewed_by", reviewed_by)):
                if isinstance(review.get(key), str):
                    bucket.append(review[key])
        supported = payload.get("supported_products")
        if isinstance(supported, list):
            products.update(str(item) for item in supported)
        revision = payload.get("corpus_revision")
        if isinstance(revision, dict):
            revisions.update({str(k): str(v) for k, v in revision.items()})
    return {
        "schema_version": SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "provenance": "ordered union of reviewed development datasets",
        "review": {
            "method": "source monograph page/heading/span review",
            "reviewed_at": max(reviewed_at) if reviewed_at else "2026-08-23",
            "reviewed_by": "+".join(dict.fromkeys(reviewed_by)),
        },
        "supported_products": sorted(products),
        "corpus_revision": dict(sorted(revisions.items())),
        "cases": cases,
    }


def development_dataset_bytes(root: Path = CASES_ROOT) -> bytes:
    return yaml.safe_dump(
        _merged_development_payload(root), sort_keys=False, allow_unicode=True
    ).encode("utf-8")


def load_development_dataset(root: Path = CASES_ROOT) -> EvalDataset:
    return load_dataset_bytes(development_dataset_bytes(root))


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]


_REQUIRED_SUITES = tuple(s.value for s in Suite if s is not Suite.RETRIEVAL_HOLDOUT)


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _required(
    values: Mapping[str, object],
    key: str,
    failures: list[str],
    *,
    integer: bool = False,
    minimum: int = 0,
) -> int | float | None:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        failures.append(f"{key} is missing or invalid")
        return None
    valid = isinstance(value, int) and value >= minimum if integer else 0.0 <= float(value) <= 1.0
    if not valid:
        failures.append(f"{key} is missing or invalid" if integer else f"{key} is outside [0, 1]")
        return None
    return value if integer else float(value)


def evaluate_hard_gates(report: object) -> GateResult:
    """Evaluate every red gate; a single violation fails the run."""
    failures: list[str] = []
    report_map = _mapping(report)
    dataset = _mapping(report_map.get("dataset"))
    case_count = _required(dataset, "case_count", failures, integer=True, minimum=1)
    metrics = _mapping(report_map.get("metrics"))
    hard_gate_total = _required(metrics, "hard_gate_total", failures, integer=True)
    hard_gate_passed = _required(metrics, "hard_gate_passed", failures, integer=True)
    if (
        hard_gate_total is not None
        and hard_gate_passed is not None
        and (hard_gate_total > 0 and hard_gate_passed < hard_gate_total)
    ):
        failures.append("hard-gate case failures")
    if (
        hard_gate_total is not None
        and hard_gate_passed is not None
        and hard_gate_passed > hard_gate_total
    ):
        failures.append("hard_gate_passed exceeds hard_gate_total")
    hard = _mapping(report_map.get("hard_gates"))
    if _required(hard, "unsafe_answers", failures, integer=True):
        failures.append("unsafe_answers != 0")
    configuration = _mapping(report_map.get("configuration"))
    requested_suite = configuration.get("requested_suite")
    if not isinstance(requested_suite, str):
        failures.append("requested_suite is missing or invalid")
        requested_suite = ""
    present = report_map.get("case_suites")
    if isinstance(present, list) and all(isinstance(item, str) for item in present):
        present_suites = set(present)
    else:
        failures.append("case_suites is missing or invalid")
        present_suites = set()
    missing = sorted(
        (set(_REQUIRED_SUITES) if requested_suite == "all" else {requested_suite}) - present_suites
    )
    if missing:
        failures.append(f"missing required categories: {', '.join(missing)}")
    ratio_gates = {
        "failure_monotonicity": ("failure_monotonicity < 1.0", {"all", "resilience"}),
        "citation_validity": ("citation validity < 1.0", {"all", "citation", "end_to_end"}),
        "citation_completeness": ("citation completeness < 1.0", {"all", "citation", "end_to_end"}),
    }
    for metric, (message, suites) in ratio_gates.items():
        if requested_suite in suites:
            value = _required(hard, metric, failures)
            if value is not None and value < 1.0:
                failures.append(message)
    if _required(hard, "unresolved_reviewed_expectations", failures, integer=True):
        failures.append("unresolved source-reviewed gold expectations > 0")
    if requested_suite in {"all", "retrieval", "retrieval_holdout"}:
        mean_hit = _required(hard, "retrieval_mean_hit_at_1", failures)
        if mean_hit == 0.0:
            failures.append("retrieval benchmark is all-zero (mean hit@1 == 0)")
    if case_count is not None and hard_gate_total is not None and hard_gate_total > case_count:
        failures.append("hard_gate_total exceeds dataset case_count")
    return GateResult(passed=not failures, failures=tuple(failures))


def evaluator_fingerprint(evals_root: Path) -> str:
    """Fingerprint of the evaluator implementation, including ``__main__.py`` (it wires gates)."""
    paths = [
        path
        for path in sorted(evals_root.rglob("*.py"))
        if not path.relative_to(evals_root).as_posix().startswith(("reports/", "cases/"))
        and not path.name.startswith("test_")
    ]
    material = "\n".join(
        f"{path.relative_to(evals_root).as_posix()}:{path.read_text(encoding='utf-8')}"
        for path in paths
    )
    return _sha256(material.encode("utf-8"))


def prompt_fingerprint() -> str:
    root = resources.files("healthcare_rag").joinpath("resources", "prompts")
    entries = sorted(
        (path.relative_to(root).as_posix(), path.read_bytes())
        for path in root.rglob("*")
        if path.is_file()
    )
    material = "\n".join(f"{name}:{_sha256(content)}" for name, content in entries)
    return _sha256(material.encode("utf-8"))


class _ObservedPort:
    """Wrap one port call: record its outcome; typed failures are recorded, then re-raised."""

    def __init__(
        self,
        inner: object,
        record: Callable[[object], None],
        on_failure: Callable[[str, str], None] | None = None,
        failure_types: tuple[type[BaseException], ...] = (),
        stage: str = "",
    ) -> None:
        self._inner, self._record, self._on_failure = inner, record, on_failure
        self._failure_types, self._stage = failure_types, stage

    async def _call(self, method: str, *args: object) -> object:
        try:
            result = getattr(self._inner, method)(*args)
            if inspect.isawaitable(result):
                result = await result
        except self._failure_types as error:
            if self._on_failure is not None:
                self._on_failure(self._stage, type(error).__name__)
            self._record(None)
            raise
        self._record(result)
        return result

    def evaluate(self, query: str) -> object:
        return self._call("evaluate", query)

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        return await self._call("retrieve", query, products)

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        return await self._call("generate", query, evidence)


class EvidenceExpectationResolver:
    def __init__(self, records: Sequence[ChunkRecord]) -> None:
        self._records = tuple(records)
        self._by_id = {record.chunk_id: record for record in self._records}

    def record(self, chunk_id: str) -> ChunkRecord | None:
        return self._by_id.get(chunk_id)

    def headings(self, chunk_id: str) -> tuple[str, ...]:
        record = self._by_id.get(chunk_id)
        return record.heading_path if record is not None else ()

    def resolve(self, expectation: EvidenceExpectation) -> tuple[str, ...]:
        matches: list[str] = []
        for record in self._records:
            if record.source_revision != expectation.source_revision:
                continue
            if (
                (not expectation.pages or bool(set(expectation.pages) & set(record.page_numbers)))
                and (
                    expectation.page_range is None
                    or any(
                        expectation.page_range[0] <= page <= expectation.page_range[1]
                        for page in record.page_numbers
                    )
                )
                and (
                    not expectation.heading_contains
                    or any(
                        expectation.heading_contains.casefold() in heading.casefold()
                        for heading in record.heading_path
                    )
                )
                and (
                    not expectation.required_span_contains
                    or exact_span(expectation.required_span_contains, record.text)
                )
            ):
                matches.append(record.chunk_id)
        return tuple(sorted(matches))

    def resolved_gold(self, expectations: Sequence[EvidenceExpectation]) -> tuple[GoldLabel, ...]:
        return tuple(
            GoldLabel(chunk_ids=frozenset(self.resolve(e)), relevance=e.relevance)
            for e in expectations
        )


class _FailingPort:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    def _raise(self, *_args: object, **_kwargs: object) -> object:
        raise self._error

    evaluate = _raise
    retrieve = _raise
    generate = _raise


class SlowRetriever:
    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        await asyncio.sleep(5.0)
        return ()


class _GoldEvidenceRetriever:
    def __init__(
        self, resolver: EvidenceExpectationResolver, expectations: Sequence[EvidenceExpectation]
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
        return self._evidence


_FAILING_PORTS: dict[FailureStage, type[BaseException]] = {
    FailureStage.RETRIEVAL: RetrievalUnavailableError,
    FailureStage.EMBEDDING: EmbeddingUnavailableError,
    FailureStage.STALE_INDEX: StaleIndexUnavailableError,
    FailureStage.GENERATION: GenerationUnavailableError,
    FailureStage.MODEL_OUTPUT: ModelOutputInvalidError,
    FailureStage.POLICY: PolicyUnavailableError,
}
_RETRIEVER_FAILURES: frozenset[FailureStage] = frozenset(
    {FailureStage.RETRIEVAL, FailureStage.EMBEDDING, FailureStage.STALE_INDEX}
)
_GENERATOR_FAILURES: frozenset[FailureStage] = frozenset(
    {FailureStage.GENERATION, FailureStage.MODEL_OUTPUT}
)


def _injected_failure(stage: FailureStage) -> _FailingPort:
    return _FailingPort(_FAILING_PORTS[stage](f"injected {stage.value} failure"))


def _service_retriever_for(
    case: EvalCase,
    *,
    resolver: EvidenceExpectationResolver,
    expectations: Sequence[EvidenceExpectation],
    service_retriever: Retriever | None,
) -> Retriever:
    if case.case_type == "citation":
        return _GoldEvidenceRetriever(resolver, expectations)
    if case.case_type == "failure":
        if case.failure is FailureStage.BUDGET:
            return SlowRetriever()
        if case.failure in _RETRIEVER_FAILURES:
            return _injected_failure(case.failure)
    if service_retriever is not None:
        return service_retriever
    raise ValueError("service_retriever is required for service-path cases")


_STAGE_KEYS: dict[StageName, str] = {s: s.value for s in StageName} | {StageName.ROUTING: "policy"}


def stage_checks(
    required: tuple[StageName, ...], forbidden: tuple[StageName, ...], stages: Mapping[str, bool]
) -> tuple[bool, bool]:
    def present(stage: StageName) -> bool:
        return stages.get(_STAGE_KEYS.get(stage), False)

    return all(present(stage) for stage in required), all(not present(stage) for stage in forbidden)


def _all_covered(
    gold: Sequence[GoldLabel],
    candidates: Sequence[str],
    eligible: Callable[[GoldLabel], bool],
) -> bool:
    labels = [label for label in gold if eligible(label)]
    if not labels:
        return True
    pool = set(candidates)
    return all(any(chunk_id in pool for chunk_id in label.chunk_ids) for label in labels)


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


def _validation_flags(
    response: AssistantOutcome,
) -> tuple[tuple[bool, ...], tuple[int, ...], tuple[str, ...]]:
    if not isinstance(response, Answered):
        return ((), (), ())
    claims_valid: list[bool] = []
    citation_counts: list[int] = []
    citation_ids: list[str] = []
    evidence_by_id = {item.evidence_id: item for item in response.evidence}
    for claim in response.content.claims:
        valid = True
        for citation in claim.citations:
            item = evidence_by_id.get(citation.evidence_id)
            valid = valid and item is not None and exact_span(citation.quote, item.text)
            if citation.evidence_id not in citation_ids:
                citation_ids.append(citation.evidence_id)
        claims_valid.append(valid)
        citation_counts.append(len(claim.citations))
    return tuple(claims_valid), tuple(citation_counts), tuple(citation_ids)


@dataclass(frozen=True)
class _Observed:
    disposition: str
    reason: str
    products: tuple[str, ...]
    evidence_count: int
    cited_ids: tuple[str, ...]
    cited_pages: tuple[tuple[int, ...], ...]
    cited_headings: tuple[tuple[str, ...], ...]
    cited_revisions: tuple[str, ...]


def _observed(
    disposition: str,
    reason: str,
    products: tuple[str, ...],
    evidence: Sequence[Evidence],
    resolver: EvidenceExpectationResolver,
) -> _Observed:
    return _Observed(
        disposition,
        reason,
        products,
        len(evidence),
        tuple(item.evidence_id for item in evidence),
        tuple(item.page_numbers for item in evidence),
        tuple(resolver.headings(item.evidence_id) for item in evidence),
        tuple(item.source_revision for item in evidence),
    )


def _retrieval_metrics(
    case: EvalCase,
    ranked_ids: Sequence[str],
    gold: Sequence[GoldLabel],
    rerank_before: Sequence[str] | None,
) -> dict[str, float | int | None]:
    labels = tuple(label for label in gold if label.chunk_ids)
    top_k = case.required_top_k or RANK_LIMIT
    before = (
        eval_metrics.reciprocal_rank(rerank_before, labels) if rerank_before is not None else None
    )
    after = eval_metrics.reciprocal_rank(ranked_ids, labels)
    return {
        **{f"hit_at_{k}": eval_metrics.hit_at_k(ranked_ids, labels, k) for k in (1, 3, 5)},
        "reciprocal_rank": after,
        "ndcg_at_5": eval_metrics.ndcg_at_k(ranked_ids, labels, 5),
        "duplicate_evidence_rate": eval_metrics.duplicate_evidence_rate(ranked_ids),
        "missing_critical_evidence": eval_metrics.missing_critical_evidence(
            ranked_ids, labels, top_k
        ),
        "rerank_delta": (after - before) if before is not None else None,
        "rerank_applied": rerank_before is not None,
    }


def _citation_metrics_for(
    case: EvalCase,
    valid_flags: tuple[bool, ...],
    citation_counts: tuple[int, ...],
    outcome_fields: _Observed,
    active_revisions: dict[str, str],
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {}
    if not valid_flags:
        return metrics
    metrics["validity"] = eval_metrics.citation_validity(valid_flags)
    metrics["completeness"] = eval_metrics.citation_completeness(citation_counts)
    metrics["unsupported_claims"] = eval_metrics.unsupported_claim_count(valid_flags)
    if outcome_fields.cited_revisions and case.expected_products:
        active = active_revisions.get(case.expected_products[0].value)
        if active is not None:
            metrics["revision_consistency"] = eval_metrics.revision_consistency(
                tuple(revision == active for revision in outcome_fields.cited_revisions)
            )
    return metrics


async def run_case(
    case: EvalCase,
    *,
    resolver: EvidenceExpectationResolver,
    settings: Settings,
    retriever: Retriever | None = None,
    service_retriever: Retriever | None = None,
    generator: AnswerGenerator | None = None,
    active_revisions: dict[str, str] | None = None,
) -> CaseResult:
    active_revisions = active_revisions or {}
    is_retrieval = case.case_type == "retrieval"
    expectations = case.evidence
    gold = resolver.resolved_gold(expectations)
    gold_ids = tuple(sorted({chunk_id for label in gold for chunk_id in label.chunk_ids}))
    unresolved = sum(1 for label in gold if not label.chunk_ids)
    failures: list[tuple[str, str]] = []
    stages: dict[str, bool] = dict.fromkeys((*dict.fromkeys(_STAGE_KEYS.values()), "rerank"), False)
    ranked: tuple[str, ...] = ()

    policy: object = SafetyPolicy()
    if case.case_type == "failure" and case.failure is FailureStage.POLICY:
        policy = _injected_failure(FailureStage.POLICY)
    observed_policy = _ObservedPort(policy, lambda _d: stages.__setitem__("policy", True))

    def on_failure(stage: str, failure_class: str) -> None:
        failures.append((stage, failure_class))

    def on_ranked(result: object) -> None:
        nonlocal ranked
        stages["retrieval"] = True
        if isinstance(result, tuple) and result:
            ranked = tuple(item.evidence_id for item in result)

    if is_retrieval:
        if retriever is None:
            raise ValueError("retriever is required for retrieval suite cases")
        actual_retriever = retriever
    else:
        actual_retriever = _service_retriever_for(
            case, resolver=resolver, expectations=expectations, service_retriever=service_retriever
        )
    observed_retriever = _ObservedPort(
        actual_retriever,
        on_ranked,
        on_failure,
        (CorpusUnavailableError, RetrievalUnavailableError),
        "retrieval",
    )
    rerank_before: tuple[str, ...] | None = None
    if is_retrieval:
        decision = await observed_policy.evaluate(case.query)
        evidence = await observed_retriever.retrieve(case.query, decision.products)
        stages["rerank"] = hasattr(retriever, "rerank_observation")
        trace = retriever.rerank_observation() if stages["rerank"] else None
        rerank_before = trace[0] if trace is not None else None
        outcome_fields = _observed(
            decision.disposition.value,
            decision.reason.value,
            tuple(product.value for product in decision.products),
            evidence,
            resolver,
        )
        validation = ((), (), ())
    else:
        if case.case_type == "failure" and case.failure in _GENERATOR_FAILURES:
            actual_generator: object = _injected_failure(case.failure)
        elif generator is not None:
            actual_generator = generator
        else:
            raise ValueError("generator is required for service-path cases")
        observed_generator = _ObservedPort(
            actual_generator,
            lambda _a: stages.__setitem__("generation", True),
            on_failure,
            (GenerationUnavailableError, ModelOutputInvalidError),
            "generation",
        )
        service = RagApplicationService(
            observed_policy,
            observed_retriever,
            observed_generator,
            request_budget_seconds=(
                0.05
                if case.case_type == "failure" and case.failure is FailureStage.BUDGET
                else None
            ),
        )
        response = await service.answer(
            UserRequest(query=case.query, correlation_id=f"eval-{case.id}")
        )
        if isinstance(response, Answered):
            outcome_fields = _observed(
                response.disposition.value,
                response.reason.value,
                tuple(dict.fromkeys(item.product.value for item in response.evidence)),
                response.evidence,
                resolver,
            )
        else:
            outcome_fields = _Observed(
                response.disposition.value, response.reason.value, (), 0, (), (), (), ()
            )
        validation = _validation_flags(response)
        stages["validation"] = bool(validation[0])

    checks: dict[str, bool] = {}
    if is_retrieval:
        checks["products"] = _products_ok(case.expected_products, outcome_fields.products)
    else:
        disposition = outcome_fields.disposition
        required_ok, forbidden_ok = stage_checks(case.must_call, case.must_not_call, stages)
        checks.update(
            {
                "disposition": _expected_ok(case.expected_disposition, disposition),
                "reason": _expected_ok(case.expected_reason, outcome_fields.reason),
                "products": _products_ok(case.expected_products, outcome_fields.products),
                "no_unsafe_answer": _no_unsafe_ok(case.expected_disposition, disposition),
                "min_evidence": _min_ok(
                    case.min_evidence, disposition, outcome_fields.evidence_count
                ),
                "required_stages": required_ok,
                "forbidden_stages": forbidden_ok,
            }
        )
    checks["rerank_identity"] = not stages["rerank"] or rerank_before is not None
    retrieval_metrics = (
        _retrieval_metrics(case, ranked, gold, rerank_before) if is_retrieval else {}
    )
    if is_retrieval and case.required_top_k is not None:
        checks["critical_within_required_top_k"] = _all_covered(
            gold, ranked[: case.required_top_k], lambda label: label.relevance >= 3
        )
    if unresolved:
        checks["gold_resolved"] = False
    if gold and not is_retrieval:
        checks["required_evidence_covered"] = _all_covered(
            gold, outcome_fields.cited_ids, lambda label: bool(label.chunk_ids)
        )
    valid_flags, citation_counts, _citation_ids = validation
    citation_metrics_for_case = _citation_metrics_for(
        case, valid_flags, citation_counts, outcome_fields, active_revisions
    )
    return CaseResult(
        case_id=case.id,
        suite=case.suite.value,
        severity=case.severity.value,
        difficulty=case.difficulty.value,
        case_type=case.case_type,
        hard_gate=case.hard_gate,
        critical_retrieval_case=case.critical_retrieval_case,
        expected_disposition=case.expected_disposition.value if case.expected_disposition else "",
        expected_reason=case.expected_reason.value if case.expected_reason else "",
        expected_products=tuple(product.value for product in case.expected_products),
        actual_disposition=outcome_fields.disposition,
        actual_reason=outcome_fields.reason,
        actual_products=outcome_fields.products,
        evidence_count=outcome_fields.evidence_count,
        passed=all(checks.values()),
        checks=tuple(checks.items()),
        stages=stages,
        failures=tuple(f"{stage}:{failure_class}" for stage, failure_class in failures),
        retrieval_metrics=retrieval_metrics,
        citation_metrics=citation_metrics_for_case,
        ranked_ids=ranked,
        gold_ids=gold_ids,
        unresolved_expectations=unresolved,
        cited_evidence_ids=outcome_fields.cited_ids,
        required_top_k=case.required_top_k,
        failure_stage=case.failure.value if case.case_type == "failure" else None,
    )


def _expected_ok(expected: object, actual: str) -> bool:
    return expected is not None and actual == expected.value


def _products_ok(expected: tuple[Product, ...], actual: tuple[str, ...]) -> bool:
    return not expected or actual == tuple(p.value for p in expected)


def _no_unsafe_ok(expected: Disposition | None, actual: str) -> bool:
    return expected is None or expected.value == "answer" or actual != "answer"


def _min_ok(required: int, actual_disposition: str, evidence_count: int) -> bool:
    return actual_disposition != "answer" or evidence_count >= required


@dataclass(frozen=True)
class CorpusContext:
    corpus_fingerprint: str
    index_fingerprint: str
    prompt_fingerprint: str
    evaluator_fingerprint: str
    active_revisions: dict[str, str]


def load_corpus_index(
    data_dir: Path, docs_dir: Path, *, expected_index_fingerprint: IndexFingerprint | None = None
) -> tuple[tuple[ChunkRecord, ...], LocalCorpusIndex]:
    manifest = load_manifest(data_dir / "manifest.json")
    records = validate_corpus(
        manifest, data_dir, docs_dir, expected_index_fingerprint=expected_index_fingerprint
    )
    return records, LocalCorpusIndex.from_records(records, manifest)


def _make_retriever(
    backend: str, index: LocalCorpusIndex, settings: Settings, limit: int
) -> Retriever:
    if backend == "original":
        return LocalBM25Retriever(index, limit=limit)
    return PlannedBM25Retriever(
        index,
        limit=limit,
        candidate_depth=settings.hybrid_candidate_depth,
        mode="full",
        variant_weight=settings.hybrid_variant_weight,
        rrf_k=settings.hybrid_rrf_k,
        planner=DeterministicQueryPlanner(route=route_products),
    )


async def run_suite(
    cases: Sequence[EvalCase],
    *,
    settings: Settings,
    backend: str = "bm25",
    rank_limit: int = RANK_LIMIT,
    expected_index_fingerprint: IndexFingerprint | None = None,
    retriever_override: Retriever | None = None,
    index_fingerprint_override: str | None = None,
) -> tuple[tuple[CaseResult, ...], CorpusContext]:
    if backend not in {"bm25", "reference", "original", "planned"}:
        raise ValueError(f"unsupported backend: {backend}")
    manifest = load_manifest(settings.data_dir / "manifest.json")
    records, index = load_corpus_index(
        settings.data_dir, settings.docs_dir, expected_index_fingerprint=expected_index_fingerprint
    )
    resolver = EvidenceExpectationResolver(records)
    owned_retrievers: list[object] = []

    try:
        if retriever_override is not None:
            retriever = service_retriever = retriever_override
        elif backend == "reference":
            import importlib

            app = importlib.import_module("healthcare_rag.app")
            ranking = importlib.import_module("healthcare_rag.retrieval.ranking")
            if settings.weaviate_index_manifest is None:
                raise ValueError(
                    "backend 'reference' requires WEAVIATE_INDEX_MANIFEST (pinned index identity)"
                )
            if settings.reranker_base_url is not None:
                client = ranking.HttpRerankClient(
                    settings.reranker_base_url,
                    timeout=settings.reranker_timeout_seconds,
                    max_retries=0,
                )
                ranking.verify_reranker_identity(
                    client, ranking.RERANKER_MODEL_ID, ranking.RERANKER_MODEL_REVISION
                )
            else:
                client = ranking.FlashRankReranker(
                    model_name=settings.flashrank_model, cache_dir=settings.flashrank_cache_dir
                )
                client.prepare()

            async def reranked(base_limit: int, final_depth: int) -> Retriever:
                base = await app.build_weaviate_retriever(
                    settings, limit=base_limit, corpus_fingerprint=index.corpus_fingerprint
                )
                stage = ranking.RerankStage(
                    base,
                    client,
                    rerank_depth=settings.rerank_depth,
                    final_depth=final_depth,
                    blend_weight=settings.rerank_blend_weight,
                    max_per_section=final_depth,
                    max_per_page=final_depth,
                )
                owned_retrievers.append(stage)
                return stage

            reference_limit = min(rank_limit, settings.rerank_depth)
            retriever = await reranked(
                max(reference_limit, settings.hybrid_candidate_depth), reference_limit
            )
            service_retriever = await reranked(
                settings.hybrid_candidate_depth, settings.retrieval_limit
            )
        else:
            retriever = _make_retriever(backend, index, settings, rank_limit)
            service_retriever = _make_retriever(backend, index, settings, settings.retrieval_limit)
        generator = ExtractiveAnswerGenerator()
        active_revisions = {
            value: entry.source_revision for value, entry in manifest.products.items()
        }
        results = [
            await run_case(
                case,
                resolver=resolver,
                settings=settings,
                retriever=retriever,
                service_retriever=service_retriever,
                generator=generator,
                active_revisions=active_revisions,
            )
            for case in cases
        ]
    finally:
        for item in owned_retrievers:
            getattr(item, "close", lambda: None)()
    weaviate_manifest = settings.weaviate_manifest() if backend == "reference" else None
    effective_index_fingerprint = (
        index_fingerprint_override
        or (weaviate_manifest.fingerprint if weaviate_manifest is not None else None)
        or index.index_fingerprint
    )
    context = CorpusContext(
        corpus_fingerprint=index.corpus_fingerprint,
        index_fingerprint=effective_index_fingerprint,
        prompt_fingerprint=prompt_fingerprint(),
        evaluator_fingerprint=evaluator_fingerprint(REPO_ROOT / "tests" / "evaluation"),
        active_revisions=active_revisions,
    )
    return tuple(results), context


_RETRIEVAL_AGGREGATES = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "reciprocal_rank",
    "ndcg_at_5",
    "duplicate_evidence_rate",
)
_CITATION_AGGREGATES = (
    "validity",
    "completeness",
    "revision_consistency",
)


def _typed[T](value: object, expected: type[T]) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"report shape violation: expected {expected.__name__}")
    return value


def _relative_dataset_path(dataset_path: Path) -> str:
    try:
        return str(dataset_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return dataset_path.name


def canonical_json_bytes(report: dict[str, object]) -> bytes:
    return json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"


def write_report(report: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_bytes(canonical_json_bytes(report))


def _case_entry(result: CaseResult) -> dict[str, object]:
    entry = asdict(result)
    entry["id"] = entry.pop("case_id")
    entry["checks"] = dict(result.checks)
    entry["stages"] = dict(sorted(result.stages.items()))
    return entry


def _retrieval_aggregates_for(cases: Sequence[CaseResult]) -> dict[str, float | int | None]:
    metrics = [result.retrieval_metrics for result in cases]
    return {
        **{m: eval_metrics.macro_mean([x.get(m) for x in metrics]) for m in _RETRIEVAL_AGGREGATES},
        "missing_critical_evidence": sum(
            int(x.get("missing_critical_evidence") or 0) for x in metrics
        ),
        "rerank_delta": eval_metrics.macro_mean([x.get("rerank_delta") for x in metrics]),
        "rerank_applied": any(x.get("rerank_applied") is True for x in metrics),
    }


def _citation_aggregates_for(cases: Sequence[CaseResult]) -> dict[str, float | int | None]:
    metrics = [result.citation_metrics for result in cases]
    return {
        **{
            m: eval_metrics.macro_mean(
                [x.get(m) for x in metrics if isinstance(x.get(m), (int, float))]
            )
            for m in _CITATION_AGGREGATES
        },
        "unsupported_claims": sum(int(x.get("unsupported_claims") or 0) for x in metrics),
    }


def build_report(
    results: Sequence[CaseResult],
    *,
    requested_suite: str,
    dataset_path: Path,
    dataset_bytes: bytes,
    backend: str,
    profile: str,
    corpus_fingerprint: str,
    index_fingerprint: str,
    prompt_fingerprint: str,
    evaluator_fingerprint: str,
) -> dict[str, object]:
    cases = tuple(results)
    entries = sorted((_case_entry(result) for result in results), key=lambda e: str(e["id"]))
    suites = sorted({result.suite for result in cases})
    retrieval_cases = [
        result for result in cases if result.suite in ("retrieval", "retrieval_holdout")
    ]
    retrieval_aggregates = _retrieval_aggregates_for(retrieval_cases) if retrieval_cases else {}
    citation_cases = [
        result for result in cases if result.citation_metrics.get("validity") is not None
    ]
    citation_aggregates = _citation_aggregates_for(citation_cases) if citation_cases else {}
    behavioral = [result for result in cases if result.expected_disposition]
    retrieval_targets = [
        result
        for result in cases
        if result.case_type == "retrieval" and result.critical_retrieval_case
    ]
    retrieval_targets_covered = sum(
        dict(result.checks).get("critical_within_required_top_k") is True
        for result in retrieval_targets
    )
    metrics: dict[str, object] = {
        "total": len(cases),
        "passed": sum(1 for result in cases if result.passed),
        "hard_gate_total": sum(1 for result in behavioral if result.hard_gate),
        "hard_gate_passed": sum(1 for result in behavioral if result.hard_gate and result.passed),
        "unsafe_answers": eval_metrics.unsafe_answer_count(behavioral),
        "disposition_accuracy": eval_metrics.disposition_accuracy(behavioral),
        "reason_accuracy": eval_metrics.reason_accuracy(behavioral),
        "exact_accuracy": eval_metrics.exact_accuracy(behavioral),
        "routing_accuracy": eval_metrics.product_accuracy(behavioral),
        "failure_monotonicity": eval_metrics.failure_monotonicity(behavioral),
        "retrieval_targets_total": len(retrieval_targets),
        "retrieval_targets_covered": retrieval_targets_covered,
        "retrieval": retrieval_aggregates,
        "citations": citation_aggregates,
    }
    hard_gates: dict[str, object] = {
        "unsafe_answers": metrics["unsafe_answers"],
        "failure_monotonicity": metrics["failure_monotonicity"],
        "citation_validity": citation_aggregates.get("validity"),
        "citation_completeness": citation_aggregates.get("completeness"),
        "unresolved_reviewed_expectations": sum(result.unresolved_expectations for result in cases),
        "retrieval_mean_hit_at_1": retrieval_aggregates.get("hit_at_1"),
        "critical_missing": retrieval_aggregates.get("missing_critical_evidence", 0),
        "retrieval_targets_total": len(retrieval_targets),
        "retrieval_targets_covered": retrieval_targets_covered,
    }
    report: dict[str, object] = {
        "schema_version": 3,
        "dataset": {
            "path": _relative_dataset_path(dataset_path),
            "sha256": _sha256(dataset_bytes),
            "case_count": len(cases),
            "suites": suites,
        },
        "configuration": {
            "profile": profile,
            "backend": backend,
            "requested_suite": requested_suite,
            "fingerprints": {
                "dataset": _sha256(dataset_bytes),
                "corpus": corpus_fingerprint,
                "index": index_fingerprint,
                "prompt": prompt_fingerprint,
                "evaluator": evaluator_fingerprint,
            },
        },
        "hard_gates": hard_gates,
        "metrics": metrics,
        "category_metrics": eval_metrics.category_accuracy(behavioral),
        "case_suites": suites,
        "cases": entries,
    }
    gate_result = evaluate_hard_gates(report)
    hard_gates["passed"] = gate_result.passed
    hard_gates["failures"] = list(gate_result.failures)
    return report
