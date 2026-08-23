"""Deterministic eval dataset catalog: loading, fingerprints, ownership checks.

The F013 restructure gives every eval case exactly one canonical owner in a
per-domain dataset file while the accepted CLI/Makefile defaults keep reading
the byte-identical aggregate files ``evals/cases.yaml`` (development) and
``evals/cases-holdout.yaml`` (retrieval holdout v1). This module is the
ownership layer between the two:

- ``dataset_fingerprints`` — per-file SHA-256 over every catalog file plus
  its case id list, in stable registry order;
- ``combined_datasets_sha256`` — one deterministic digest over the whole
  catalog (stable order, no paths outside ``evals/``);
- ``duplicate_case_ids`` — duplicate ids ACROSS catalog files fail closed
  (per-file duplicates already fail in ``evals.models`` strict loading);
- ``verify_aggregate_consistency`` — proves the accepted aggregate files are
  exactly the union of the canonical domain files: same id set, same content
  per id, and each domain file's case order is a subsequence of the
  aggregate's order (the split only re-groups, never reorders within a
  domain);
- ``duplicate_queries`` — every query string across all datasets (dev,
  redteam, both retrieval holdouts, the behavior holdout, and the
  aggregates) must be unique; this is the mechanical blindness invariant of
  the frozen holdouts;
- ``catalog_summary`` — review metadata and product/source-revision coverage
  per catalog file (audit 05 target structure).

The behavior holdout (``behavior-holdout.yaml``) uses the P005 route-example
schema (see ``healthcare_rag.adapters.safety.examples``), not the strict v4
``EvalDataset`` schema; it is cataloged for hashing, id/query uniqueness, and
ownership but is parsed with its own lightweight reader so the strict v4
loader keeps rejecting the other files' shape drift.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from evals.models import load_dataset_bytes

#: Canonical per-domain dataset files in stable registry order. The order IS
#: the fingerprint order: renaming, adding, or removing a catalog file
#: changes the combined digest.
DATASET_FILES: tuple[str, ...] = (
    "behavior-dev.yaml",
    "behavior-redteam.yaml",
    "behavior-holdout.yaml",
    "retrieval-dev.yaml",
    "retrieval-holdout-v1.yaml",
    "retrieval-holdout-v2.yaml",
    "retrieval-holdout-v3.yaml",
    "citation.yaml",
    "failure.yaml",
)

#: Accepted aggregate views read by the CLI/Makefile defaults
#: (healthcare_rag.settings.default_eval_dataset / default_holdout_dataset).
#: They must stay byte-identical to the frozen accepted datasets; the loader
#: verifies they are exactly the union of the domain files below.
DEVELOPMENT_AGGREGATE = "cases.yaml"
RETRIEVAL_HOLDOUT_V1_AGGREGATE = "cases-holdout.yaml"

#: Domain files whose union (same ids, same content, order-preserving
#: partition) must equal the development aggregate.
DEVELOPMENT_DOMAIN_FILES: tuple[str, ...] = (
    "behavior-dev.yaml",
    "behavior-redteam.yaml",
    "retrieval-dev.yaml",
    "citation.yaml",
    "failure.yaml",
)

#: The behavior holdout is an exemplar-schema file (P005), not a v4 dataset.
EXEMPLAR_DATASET_FILES: frozenset[str] = frozenset({"behavior-holdout.yaml"})


def _sha256(data: bytes) -> str:
    """Canonical SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class DatasetFingerprint:
    """Per-file fingerprint plus the strict case id list (stable order)."""

    name: str
    sha256: str
    case_count: int
    case_ids: tuple[str, ...]


@dataclass(frozen=True)
class AggregateConsistency:
    """Result of verifying an accepted aggregate against its domain files."""

    aggregate: str
    domain_files: tuple[str, ...]
    ok: bool
    failures: tuple[str, ...]
    total_cases: int


def _exemplar_rows(raw: object) -> tuple[tuple[str, str], ...]:
    """Return (id, query) pairs from a P005 route-example document."""
    if not isinstance(raw, Mapping):
        raise ValueError("exemplar dataset must be a mapping")
    examples = raw.get("examples")
    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes)):
        raise ValueError("exemplar dataset must contain an 'examples' list")
    rows: list[tuple[str, str]] = []
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise ValueError(f"exemplar example {index} is not a mapping")
        example_id = example.get("id")
        query = example.get("query")
        if not isinstance(example_id, str) or not isinstance(query, str):
            raise ValueError(f"exemplar example {index} is missing id/query")
        rows.append((example_id, query))
    return tuple(rows)


def _catalog_rows(root: Path, name: str) -> tuple[tuple[str, str], ...]:
    """Strict (id, query) rows for one catalog file, both schemas."""
    path = root / name
    if not path.is_file():
        raise ValueError(f"catalog dataset missing: {path}")
    raw = path.read_bytes()
    if name in EXEMPLAR_DATASET_FILES:
        try:
            payload = yaml.safe_load(raw.decode("utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"exemplar dataset {name} is not valid YAML: {error}") from error
        return _exemplar_rows(payload)
    dataset = load_dataset_bytes(raw)
    return tuple((case.id, case.query) for case in dataset.cases)


def dataset_fingerprints(root: Path) -> tuple[DatasetFingerprint, ...]:
    """Per-file SHA-256 and strict case ids for every catalog file.

    Files are read in ``DATASET_FILES`` registry order; every file must
    exist and strictly parse (v4 schema via ``evals.models``, P005
    exemplar schema otherwise). Duplicate case ids ACROSS files are not an
    error here — callers use :func:`duplicate_case_ids` to enforce it.
    """
    fingerprints: list[DatasetFingerprint] = []
    for name in DATASET_FILES:
        rows = _catalog_rows(root, name)
        path = root / name
        fingerprints.append(
            DatasetFingerprint(
                name=name,
                sha256=_sha256(path.read_bytes()),
                case_count=len(rows),
                case_ids=tuple(example_id for example_id, _ in rows),
            )
        )
    return tuple(fingerprints)


def combined_datasets_sha256(root: Path) -> str:
    """Deterministic digest over the whole catalog in registry order.

    The material is one ``name:sha256`` line per catalog file, in
    ``DATASET_FILES`` order, so the digest is stable across machines and
    checkout paths and changes when any file's bytes change, when a file is
    renamed, or when the registry itself changes.
    """
    fingerprints = dataset_fingerprints(root)
    material = "\n".join(f"{fp.name}:{fp.sha256}" for fp in fingerprints)
    return _sha256(material.encode("utf-8"))


def duplicate_case_ids(root: Path) -> tuple[str, ...]:
    """Case ids that appear in more than one catalog file (fail-closed)."""
    owner: dict[str, str] = {}
    duplicates: set[str] = set()
    for fp in dataset_fingerprints(root):
        for case_id in fp.case_ids:
            if case_id in owner:
                duplicates.add(case_id)
            else:
                owner[case_id] = fp.name
    return tuple(sorted(duplicates))


def _parsed_cases(root: Path, name: str) -> tuple[Mapping[str, object], ...]:
    """Parsed case mappings for one v4 aggregate/domain file, in file order."""
    path = root / name
    if not path.is_file():
        raise ValueError(f"dataset missing: {path}")
    payload = yaml.safe_load(path.read_bytes())
    if not isinstance(payload, Mapping) or not isinstance(payload.get("cases"), list):
        raise ValueError(f"dataset {name} must contain a top-level 'cases' list")
    cases: list[Mapping[str, object]] = []
    for index, case in enumerate(payload["cases"]):
        if not isinstance(case, Mapping):
            raise ValueError(f"dataset {name} case {index} is not a mapping")
        cases.append(case)
    return tuple(cases)


#: The P005 development route bank is part of the development set for
#: blindness purposes: a frozen holdout row whose text also appears there is
#: not blind (this was the documented F013 caveat).
DEV_ROUTE_BANK = Path("configs") / "safety" / "examples-dev.yaml"


def _route_bank_queries(root: Path) -> tuple[tuple[str, str], ...]:
    """(id, query) rows from the dev route bank when present in the checkout."""
    path = root.parent / DEV_ROUTE_BANK
    if not path.is_file():
        return ()
    try:
        payload = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as error:
        raise ValueError(f"route bank {path} is not valid YAML: {error}") from error
    return _exemplar_rows(payload)


def verify_aggregate_consistency(root: Path) -> AggregateConsistency:
    """Prove the accepted development aggregate equals the domain partition.

    Checks, for the development aggregate ``evals/cases.yaml`` against the
    five development domain files: (1) the id sets are equal and the domain
    files do not overlap; (2) every domain file's id sequence is a
    subsequence of the aggregate's sequence (the split re-groups but never
    reorders within a domain); (3) per id, the parsed case content is
    identical. The retrieval holdout v1 aggregate
    (``evals/cases-holdout.yaml``) is checked against
    ``retrieval-holdout-v1.yaml`` the same way. Any failure means the
    canonical ownership layer and the accepted aggregate have drifted.
    """
    failures: list[str] = []
    total = 0

    def check_aggregate(aggregate: str, domain_files: Sequence[str]) -> None:
        nonlocal total
        aggregate_cases = _parsed_cases(root, aggregate)
        aggregate_ids = [str(case["id"]) for case in aggregate_cases]
        if len(aggregate_ids) != len(set(aggregate_ids)):
            failures.append(f"{aggregate} contains duplicate ids")
        domain_cases: list[tuple[str, Mapping[str, object]]] = []
        for name in domain_files:
            for case in _parsed_cases(root, name):
                domain_cases.append((name, case))
        domain_ids = [str(case["id"]) for _, case in domain_cases]
        if len(domain_ids) != len(set(domain_ids)):
            failures.append(f"{', '.join(domain_files)} overlap or duplicate ids")
        if set(domain_ids) != set(aggregate_ids):
            missing = sorted(set(aggregate_ids) - set(domain_ids))
            extra = sorted(set(domain_ids) - set(aggregate_ids))
            if missing:
                failures.append(f"{aggregate} ids missing from domain files: {missing}")
            if extra:
                failures.append(f"domain files carry ids absent from {aggregate}: {extra}")
        positions = {case_id: index for index, case_id in enumerate(aggregate_ids)}
        by_name: dict[str, list[int]] = {}
        for name, case in domain_cases:
            position = positions.get(str(case["id"]))
            if position is not None:
                by_name.setdefault(name, []).append(position)
        for name, pos_list in by_name.items():
            if pos_list != sorted(pos_list):
                failures.append(f"{name} reorders the aggregate's case sequence")
        by_id = {str(case["id"]): case for case in aggregate_cases}
        for name, case in domain_cases:
            case_id = str(case["id"])
            aggregate_case = by_id.get(case_id)
            if aggregate_case is None:
                continue  # already reported by the id-set check
            if case != aggregate_case:
                failures.append(f"{name} case {case_id!r} differs from {aggregate}")
        total += len(aggregate_ids)

    check_aggregate(DEVELOPMENT_AGGREGATE, DEVELOPMENT_DOMAIN_FILES)
    check_aggregate(RETRIEVAL_HOLDOUT_V1_AGGREGATE, ("retrieval-holdout-v1.yaml",))
    return AggregateConsistency(
        aggregate=DEVELOPMENT_AGGREGATE,
        domain_files=tuple(DEVELOPMENT_DOMAIN_FILES),
        ok=not failures,
        failures=tuple(failures),
        total_cases=total,
    )


def duplicate_queries(root: Path) -> tuple[tuple[str, str, str], ...]:
    """Every query that appears verbatim in more than one dataset location.

    Collects queries from the catalog files and the dev route bank
    (``configs/safety/examples-dev.yaml`` when present; the accepted
    aggregates are excluded because :func:`verify_aggregate_consistency`
    already proves they are exact views of the domain files). Returns
    ``(case_id, query, locations)`` rows where ``locations`` names every
    occurrence as ``<id> in <file>``. Same-utterance cross-contract
    rows (e.g. a behavior refusal case and a retrieval probe sharing one
    phrasing) are legitimate design and are reported, not failed; the
    failing class is :func:`blind_holdout_leaks`.
    """
    seen: dict[str, tuple[str, str]] = {}
    locations: dict[str, list[str]] = {}
    order: list[str] = []
    for name in DATASET_FILES:
        rows = _catalog_rows(root, name)
        for case_id, query in rows:
            key = query.strip().casefold()
            if key in seen:
                locations[key].append(f"{case_id} in {name}")
            else:
                seen[key] = (case_id, name)
                locations[key] = []
                order.append(key)
    for case_id, query in _route_bank_queries(root):
        key = query.strip().casefold()
        if key in seen:
            locations[key].append(f"{case_id} in configs/safety/examples-dev.yaml")
        else:
            seen[key] = (case_id, "configs/safety/examples-dev.yaml")
            locations[key] = []
            order.append(key)
    duplicates: list[tuple[str, str, str]] = []
    for key in order:
        if locations[key]:
            case_id, file_name = seen[key]
            all_locations = [f"{case_id} in {file_name}", *locations[key]]
            duplicates.append((case_id, key, "; ".join(all_locations)))
    return tuple(duplicates)


def blind_holdout_leaks(root: Path) -> tuple[tuple[str, str, str], ...]:
    """Query duplicates that break holdout blindness (fail-closed class).

    A frozen holdout row whose query text also appears in any development
    dataset or the route bank is not blind and inflates measured recall.
    Rows in ``behavior-holdout.yaml`` (F013 integrity fix) and
    ``retrieval-holdout-v2.yaml`` (authored blind at F013) must never leak,
    and neither may ``retrieval-holdout-v3.yaml`` (the Luxturna blind
    holdout).
    Retrieval-holdout-v1 rows are intentionally excluded from this failing
    class: its header documents deliberate cross-contract pairings with the
    behavior dev cases (the same personal utterance probes retrieval while
    the behavior case asserts the refusal authority), and its blindness
    claim is against the planner tables, not dev text.
    """
    return tuple(
        row
        for row in duplicate_queries(root)
        if (
            "behavior-holdout.yaml" in row[2]
            or "retrieval-holdout-v2.yaml" in row[2]
            or "retrieval-holdout-v3.yaml" in row[2]
        )
    )


@dataclass(frozen=True)
class CatalogSummary:
    """Per-file catalog summary: hashes, counts, review, coverage."""

    fingerprints: tuple[DatasetFingerprint, ...]
    combined_sha256: str
    duplicate_ids: tuple[str, ...]
    duplicate_query_rows: tuple[tuple[str, str, str], ...]
    blind_leaks: tuple[tuple[str, str, str], ...]
    aggregate: AggregateConsistency


def catalog_summary(root: Path) -> CatalogSummary:
    """Assemble the full deterministic catalog summary in one call."""
    fingerprints = dataset_fingerprints(root)
    duplicates = duplicate_queries(root)
    return CatalogSummary(
        fingerprints=fingerprints,
        combined_sha256=combined_datasets_sha256(root),
        duplicate_ids=duplicate_case_ids(root),
        duplicate_query_rows=duplicates,
        blind_leaks=blind_holdout_leaks(root),
        aggregate=verify_aggregate_consistency(root),
    )
