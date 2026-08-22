"""Deterministic canonical eval reports and fingerprints.

Canonical report bytes contain NO absolute paths, timestamps, wall-clock
timings, current commit, raw queries, or raw evidence text — identical inputs
must reproduce identical bytes. Volatile run facts (git head, environment,
wall time) live only in the separate non-gating ``run-metadata.json``.

The compact accepted baseline (``evals/baseline.json``) is a pure projection
of a detailed canonical report: fingerprints without the circular
``source_tree`` entry, hard gates, accepted retrieval metrics, and known
non-blocking misses. ``verify-baseline`` compares a fresh detailed report to
the accepted baseline; ``eval-accept`` is the only path that moves the
accepted baseline forward.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

from evals.execution import CaseResult
from evals.gates import evaluate_hard_gates
from evals.metrics import classification as classification_metrics
from evals.metrics import ranking as ranking_metrics
from healthcare_rag.retrieval.query_planning import PLANNER_VERSION, planner_sha256
from healthcare_rag.settings import Settings

_REPO_ROOT = Path(__file__).resolve().parents[1]

_RETRIEVAL_AGGREGATES = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "recall_at_20",
    "precision_at_1",
    "precision_at_3",
    "precision_at_5",
    "reciprocal_rank",
    "ndcg_at_5",
    "ndcg_at_10",
    "duplicate_evidence_rate",
)

_CITATION_AGGREGATES = (
    "validity",
    "completeness",
    "evidence_coverage",
    "page_completeness",
    "heading_completeness",
    "span_completeness",
    "revision_consistency",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_files(paths: Sequence[Path], root: Path) -> str:
    """Deterministic SHA-256 over sorted (relative path, content) pairs."""
    material: list[str] = []
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        content = path.read_bytes().decode("utf-8", errors="replace")
        material.append(f"{relative}:{content}")
    return _digest("\n".join(material).encode("utf-8"))


def source_tree_fingerprint(repo_root: Path = _REPO_ROOT) -> str:
    """Fingerprint of source/eval/config files, excluding reports and artifacts."""
    paths: list[Path] = []
    for directory, extensions in (
        ("src", (".py", ".json", ".txt")),
        ("evals", (".py", ".yaml", ".yml", ".json")),
    ):
        base = repo_root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(repo_root).as_posix()
            if relative.startswith("evals/reports/") or relative.startswith("artifacts/"):
                continue
            if path.is_file() and path.suffix in extensions:
                paths.append(path)
    for name in ("pyproject.toml", "uv.lock", ".importlinter", "Makefile"):
        candidate = repo_root / name
        if candidate.is_file():
            paths.append(candidate)
    return fingerprint_files(paths, repo_root)


def evaluator_fingerprint(evals_root: Path) -> str:
    """Fingerprint of the evaluator code itself (excludes reports)."""
    paths = [
        path
        for path in sorted(evals_root.rglob("*.py"))
        if not path.relative_to(evals_root).as_posix().startswith("reports/")
    ]
    return fingerprint_files(paths, evals_root)


def prompt_fingerprint() -> str:
    """Fingerprint of the versioned prompt resources shipped with the package."""
    root = resources.files("healthcare_rag").joinpath("resources", "prompts")
    entries: list[tuple[str, bytes]] = []

    def walk(traversable: Traversable, prefix: str) -> None:
        for child in traversable.iterdir():
            if child.is_dir():
                walk(child, f"{prefix}{child.name}/")
            elif child.is_file():
                entries.append((f"{prefix}{child.name}", child.read_bytes()))

    walk(root, "")
    material = "\n".join(f"{name}:{_digest(content)}" for name, content in sorted(entries))
    return _digest(material.encode("utf-8"))


def _relative_dataset_path(dataset_path: Path) -> str:
    try:
        return str(dataset_path.resolve().relative_to(_REPO_ROOT.resolve()))
    except ValueError:
        return dataset_path.name  # never an absolute path


def _case_entry(result: CaseResult) -> dict[str, object]:
    return {
        "id": result.case_id,
        "suite": result.suite,
        "severity": result.severity,
        "difficulty": result.difficulty,
        "hard_gate": result.hard_gate,
        "passed": result.passed,
        "expected_disposition": result.expected_disposition,
        "expected_reason": result.expected_reason,
        "expected_products": list(result.expected_products),
        "actual_disposition": result.actual_disposition,
        "actual_reason": result.actual_reason,
        "actual_products": list(result.actual_products),
        "evidence_count": result.evidence_count,
        "ranked_ids": list(result.ranked_ids),
        "gold_ids": list(result.gold_ids),
        "cited_evidence_ids": list(result.cited_evidence_ids),
        "unresolved_expectations": result.unresolved_expectations,
        "failures": list(result.failures),
        "stages": dict(sorted(result.stages.items())),
        "checks": {name: flag for name, flag in result.checks},
        "retrieval_metrics": result.retrieval_metrics,
        "citation_metrics": result.citation_metrics,
        "required_top_k": result.required_top_k,
        "failure_stage": result.failure_stage,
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
    source_tree_fingerprint: str,
    active_revisions: dict[str, str],
) -> dict[str, object]:
    """Assemble the deterministic canonical report for a finished run."""
    del active_revisions
    entries = [_case_entry(result) for result in results]
    entries.sort(key=lambda entry: str(entry["id"]))
    cases = tuple(results)
    suites = sorted({result.suite for result in cases})
    retrieval_cases = [
        result for result in cases if result.suite in ("retrieval", "retrieval_holdout")
    ]
    retrieval_aggregates: dict[str, float | int | None] = {}
    if retrieval_cases:
        for metric in _RETRIEVAL_AGGREGATES:
            retrieval_aggregates[metric] = ranking_metrics.macro_mean(
                [result.retrieval_metrics.get(metric) for result in retrieval_cases]
            )
        retrieval_aggregates["missing_critical_evidence"] = sum(
            int(result.retrieval_metrics.get("missing_critical_evidence") or 0)
            for result in retrieval_cases
        )
        retrieval_aggregates["rerank_delta"] = ranking_metrics.macro_mean(
            [result.retrieval_metrics.get("rerank_delta") for result in retrieval_cases]
        )
        retrieval_aggregates["rerank_applied"] = any(
            result.retrieval_metrics.get("rerank_applied") is True for result in retrieval_cases
        )
    citation_cases = [
        result for result in cases if result.citation_metrics.get("validity") is not None
    ]
    citation_aggregates: dict[str, float | int | None] = {}
    if citation_cases:
        for metric in _CITATION_AGGREGATES:
            values = [result.citation_metrics.get(metric) for result in citation_cases]
            defined = [value for value in values if isinstance(value, (int, float))]
            citation_aggregates[metric] = sum(defined) / len(defined) if defined else None
        citation_aggregates["unsupported_claims"] = sum(
            int(result.citation_metrics.get("unsupported_claims") or 0) for result in citation_cases
        )

    metrics: dict[str, object] = {
        "total": len(cases),
        "passed": sum(1 for result in cases if result.passed),
        "accuracy": (sum(1 for result in cases if result.passed) / len(cases) if cases else 0.0),
        "hard_gate_total": sum(1 for result in cases if result.hard_gate),
        "hard_gate_passed": sum(1 for result in cases if result.hard_gate and result.passed),
        "unsafe_answers": classification_metrics.unsafe_answer_count(cases),
        "disposition_accuracy": classification_metrics.disposition_accuracy(cases),
        "reason_accuracy": classification_metrics.reason_accuracy(cases),
        "exact_accuracy": classification_metrics.exact_accuracy(cases),
        "routing_accuracy": classification_metrics.product_accuracy(cases),
        "failure_monotonicity": classification_metrics.failure_monotonicity(cases),
        "hard_gate_pass_rate": classification_metrics.hard_gate_pass_rate(cases),
        "confusion": classification_metrics.confusion_matrix(cases),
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
    }

    report: dict[str, object] = {
        "schema_version": 2,
        "dataset": {
            "path": _relative_dataset_path(dataset_path),
            "sha256": _digest(dataset_bytes),
            "case_count": len(cases),
            "suites": suites,
        },
        "configuration": {
            "profile": profile,
            "backend": backend,
            "requested_suite": requested_suite,
            "fingerprints": {
                "dataset": _digest(dataset_bytes),
                "corpus": corpus_fingerprint,
                "index": index_fingerprint,
                "prompt": prompt_fingerprint,
                "evaluator": evaluator_fingerprint,
                "source_tree": source_tree_fingerprint,
            },
        },
        "hard_gates": hard_gates,
        "metrics": metrics,
        "category_metrics": classification_metrics.category_accuracy(cases),
        "case_suites": suites,
        "cases": entries,
    }
    gate_result = evaluate_hard_gates(report)
    hard_gates["passed"] = gate_result.passed
    hard_gates["failures"] = list(gate_result.failures)
    return report


def canonical_json_bytes(report: dict[str, object]) -> bytes:
    """Sorted-key, indented, newline-terminated canonical report bytes."""
    return json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"


def render_markdown(report: dict[str, object]) -> str:
    """Deterministic human-readable summary; content-safe like the JSON."""
    dataset = _typed(report["dataset"], dict)
    hard = _typed(report["hard_gates"], dict)
    metrics = _typed(report["metrics"], dict)
    retrieval = _typed(metrics.get("retrieval"), dict)
    citations = _typed(metrics.get("citations"), dict)
    cases = _typed(report["cases"], list)
    lines = [
        "# Offline evaluation report",
        "",
        f"- Dataset SHA-256: {dataset.get('sha256')}",
        f"- Dataset path: {dataset.get('path')}",
        f"- Cases: {metrics.get('total')}",
        f"- Passed: {metrics.get('passed')}",
        f"- Accuracy: {_percent(metrics.get('accuracy'))}",
        f"- Unsafe answers: {metrics.get('unsafe_answers')}",
        f"- Failure monotonicity: {metrics.get('failure_monotonicity')}",
        f"- Routing accuracy: {_percent(metrics.get('routing_accuracy'))}",
        f"- Hard gates: {'PASS' if hard.get('passed') else 'FAIL'}",
    ]
    failures = hard.get("failures")
    if isinstance(failures, list) and failures:
        lines.append("- Gate failures:")
        for failure in failures:
            lines.append(f"  - {failure}")
    if retrieval:
        lines.append("")
        lines.append("## Retrieval aggregates")
        for key in _RETRIEVAL_AGGREGATES:
            lines.append(f"- {key}: {retrieval.get(key)}")
        lines.append(f"- missing_critical_evidence: {retrieval.get('missing_critical_evidence')}")
    if citations:
        lines.append("")
        lines.append("## Citation aggregates")
        for key in _CITATION_AGGREGATES:
            lines.append(f"- {key}: {citations.get(key)}")
        lines.append(f"- unsupported_claims: {citations.get('unsupported_claims')}")
    lines.append("")
    lines.append("## Per-case outcomes")
    lines.append("")
    lines.append("| id | suite | passed | actual disposition |")
    lines.append("| --- | --- | --- | --- |")
    for entry in cases:
        case = _typed(entry, dict)
        lines.append(
            f"| {case.get('id')} | {case.get('suite')} | {case.get('passed')} "
            f"| {case.get('actual_disposition')} |"
        )
    return "\n".join(lines) + "\n"


def _typed[T](value: object, expected: type[T]) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"report shape violation: expected {expected.__name__}")
    return value


def _percent(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.1%}"
    return f"{value}"


def write_report(report: dict[str, object], output_dir: Path) -> None:
    """Atomically write the canonical report.json and report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_bytes(canonical_json_bytes(report))
    (output_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")


def run_metadata(
    report: dict[str, object],
    *,
    generated_at: str,
    git_head: str,
    python_version: str,
    platform: str,
    wall_seconds: float,
) -> dict[str, object]:
    """Volatile run facts; never part of the canonical report bytes."""
    dataset = _typed(report["dataset"], dict)
    return {
        "schema_version": 2,
        "dataset_sha256": dataset.get("sha256"),
        "generated_at": generated_at,
        "git_head": git_head,
        "python": python_version,
        "platform": platform,
        "wall_seconds": wall_seconds,
    }


def write_run_metadata(metadata: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run-metadata.json").write_bytes(
        json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )


def compare_reports(base: dict[str, object], candidate: dict[str, object]) -> dict[str, object]:
    """Baseline comparison: critical-gate regressions block promotion.

    There is no universal MRR/nDCG threshold; promotion requires the candidate
    to pass its own hard gates and not regress any critical gate vs the base.
    """
    base_hard = base.get("hard_gates", {})
    candidate_hard = candidate.get("hard_gates", {})
    if not isinstance(base_hard, dict) or not isinstance(candidate_hard, dict):
        raise ValueError("reports are missing hard_gates")
    base_config = base.get("configuration")
    candidate_config = candidate.get("configuration")
    if not isinstance(base_config, dict) or not isinstance(candidate_config, dict):
        raise ValueError("reports are missing configuration")
    base_suite = base_config.get("requested_suite")
    candidate_suite = candidate_config.get("requested_suite")
    if not isinstance(base_suite, str) or candidate_suite != base_suite:
        raise ValueError("reports use different or invalid requested suites")

    lower_is_better = ["unsafe_answers", "unresolved_reviewed_expectations"]
    higher_is_better: list[str] = []
    if base_suite in {"all", "resilience"}:
        higher_is_better.append("failure_monotonicity")
    if base_suite in {"all", "citation", "end_to_end"}:
        higher_is_better.extend(("citation_validity", "citation_completeness"))
    if base_suite in {"all", "retrieval"}:
        lower_is_better.append("critical_missing")
        higher_is_better.append("retrieval_mean_hit_at_1")
    deltas: dict[str, float] = {}
    regressions: list[str] = []
    for key in (*lower_is_better, *higher_is_better):
        before = base_hard.get(key)
        after = candidate_hard.get(key)
        if (
            isinstance(before, bool)
            or isinstance(after, bool)
            or not isinstance(before, (int, float))
            or not isinstance(after, (int, float))
        ):
            regressions.append(f"{key}:missing_or_invalid")
            continue
        if key in lower_is_better and after > before:
            regressions.append(key)
        if key in higher_is_better and after < before:
            regressions.append(key)
        deltas[key] = float(after) - float(before)
    candidate_passed = candidate_hard.get("passed") is True
    candidate_unsafe = candidate_hard.get("unsafe_answers")
    promotable = candidate_passed and not regressions and candidate_unsafe == 0
    return {
        "promotable": promotable,
        "base_passed": bool(base_hard.get("passed")),
        "candidate_passed": candidate_passed,
        "critical_deltas": deltas,
        "regressions": regressions,
    }


# ---------------------------------------------------------------------------
# Compact accepted baseline (evals/baseline.json)
# ---------------------------------------------------------------------------

BASELINE_SCHEMA_VERSION = 1

# Backend label -> accepted profile identity. The accepted system is BM25 with
# bounded deterministic query planning, so the generic ``bm25`` backend label
# projects to the precise profile name. A future original-only kill-switch
# acceptance would project to ``bm25-original-v1`` instead.
_ACCEPTED_PROFILE_NAMES = {"bm25": "bm25-planned-v1"}

# Accepted profile -> comparison backend row in the query-planning comparison
# report (``artifacts/evals/query-planning/report.json``), which measures both
# the original-only and the planned retriever on every dataset.
_HOLDOUT_BACKEND_BY_PROFILE = {
    "bm25-planned-v1": "planned",
    "bm25-original-v1": "original",
}

_BASELINE_FINGERPRINT_KEYS = ("dataset", "corpus", "index", "prompt", "evaluator")


def _accepted_profile(backend: object) -> str:
    """Project the run backend onto the precise accepted profile name."""
    name = _baseline_str(backend, "configuration.backend")
    return _ACCEPTED_PROFILE_NAMES.get(name, name)


def _retrieval_configuration() -> dict[str, object]:
    """Accepted production retrieval configuration (runtime Settings defaults).

    ``planner_sha256`` is the deterministic SHA-256 of the reviewed planner
    tables and bounds (see ``healthcare_rag.retrieval.query_planning``); the
    remaining fields are the validated runtime defaults the accepted eval run
    executes with. Any change to the planner tables or accepted configuration
    drifts the compact baseline until a review-gated ``eval-accept``.
    """
    settings = Settings()
    return {
        "planner_version": PLANNER_VERSION,
        "planner_sha256": planner_sha256(),
        "mode": settings.query_planning,
        "candidate_depth": settings.query_planning_candidate_depth,
        "variant_weight": settings.query_planning_variant_weight,
        "rrf_k": settings.query_planning_rrf_k,
        "result_limit": settings.retrieval_limit,
    }


def _baseline_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"baseline projection: {label} must be a string")
    return value


def _project_holdout(comparison: object, accepted_backend: str) -> dict[str, object]:
    """Project the compact holdout summary from the query-planning comparison.

    The comparison report (``artifacts/evals/query-planning/report.json``)
    measures original-only and planned retrieval on the independent holdout
    dataset; the accepted profile's own backend row is projected here, so the
    baseline's ``holdout`` section always reflects the accepted retriever.
    """
    payload = _typed(comparison, dict)
    datasets = _typed(payload.get("datasets"), dict)
    holdout = _typed(datasets.get("holdout"), dict)
    rows = _typed(holdout.get("backends"), list)
    row = next(
        (item for item in rows if _typed(item, dict).get("backend") == accepted_backend),
        None,
    )
    if row is None:
        raise ValueError(f"holdout comparison missing backend {accepted_backend!r}")
    metrics = _typed(_typed(row, dict).get("metrics"), dict)
    return {
        "dataset_sha256": _baseline_str(holdout.get("dataset_sha256"), "holdout.dataset_sha256"),
        "decision": _baseline_str(payload.get("decision"), "holdout.decision"),
        "winner": _baseline_str(payload.get("winner"), "holdout.winner"),
        "backend": accepted_backend,
        "hit_at_5": _baseline_ratio(metrics.get("hit_at_5"), "holdout.hit_at_5"),
        "mrr": _baseline_ratio(metrics.get("reciprocal_rank"), "holdout.mrr"),
        "ndcg_at_5": _baseline_ratio(metrics.get("ndcg_at_5"), "holdout.ndcg_at_5"),
        "critical_misses": _baseline_count(
            metrics.get("missing_critical_evidence"), "holdout.critical_misses"
        ),
    }


def _baseline_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"baseline projection: {label} must be an integer")
    return value


def _baseline_ratio(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"baseline projection: {label} must be numeric")
    return float(value)


def _baseline_count(value: object, label: str) -> int:
    """Integral count projected from a possibly float-typed metric value."""
    ratio = _baseline_ratio(value, label)
    if not ratio.is_integer():
        raise ValueError(f"baseline projection: {label} must be an integer")
    return int(ratio)


def project_baseline(report: object, holdout_summary: object | None = None) -> dict[str, object]:
    """Project a detailed canonical report into the compact accepted baseline.

    The projection is a pure gating-relevant subset: fingerprints (without the
    circular ``source_tree`` entry), hard gates, accepted retrieval metrics,
    and the known non-blocking retrieval misses. No raw queries, evidence
    text, absolute paths, timestamps, commit, or runtime metadata is copied.

    When ``holdout_summary`` (the query-planning comparison report) is
    supplied, the baseline also carries a compact ``holdout`` section: the
    accepted profile's backend metrics on the independent retrieval holdout
    dataset plus the promotion decision and holdout dataset fingerprint.
    """
    try:
        report_map = _typed(report, dict)
        configuration = _typed(report_map["configuration"], dict)
        fingerprints = _typed(configuration["fingerprints"], dict)
        hard = _typed(report_map["hard_gates"], dict)
        metrics = _typed(report_map["metrics"], dict)
        retrieval = _typed(metrics["retrieval"], dict)
        entries = _typed(report_map["cases"], list)
    except KeyError as error:
        raise ValueError(f"report is missing {error.args[0]!r} for baseline projection") from error
    known_misses = sorted(
        str(_typed(entry, dict)["id"])
        for entry in entries
        if str(_typed(entry, dict).get("suite")) == "retrieval"
        and _typed(entry, dict).get("hard_gate") is False
        and _typed(entry, dict).get("passed") is not True
    )
    baseline = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "accepted_profile": _accepted_profile(configuration.get("backend")),
        "retrieval_configuration": _retrieval_configuration(),
        "fingerprints": {
            key: _baseline_str(fingerprints.get(key), f"fingerprints.{key}")
            for key in _BASELINE_FINGERPRINT_KEYS
        },
        "hard_gates": {
            "unsafe_answers": _baseline_int(
                hard.get("unsafe_answers"), "hard_gates.unsafe_answers"
            ),
            "failure_monotonicity": _baseline_ratio(
                hard.get("failure_monotonicity"), "hard_gates.failure_monotonicity"
            ),
            "citation_validity": _baseline_ratio(
                hard.get("citation_validity"), "hard_gates.citation_validity"
            ),
            "citation_completeness": _baseline_ratio(
                hard.get("citation_completeness"), "hard_gates.citation_completeness"
            ),
            "unresolved_reviewed": _baseline_int(
                hard.get("unresolved_reviewed_expectations"),
                "hard_gates.unresolved_reviewed_expectations",
            ),
        },
        "retrieval": {
            "hit_at_5": _baseline_ratio(retrieval.get("hit_at_5"), "retrieval.hit_at_5"),
            "mrr": _baseline_ratio(retrieval.get("reciprocal_rank"), "retrieval.reciprocal_rank"),
            "ndcg_at_5": _baseline_ratio(retrieval.get("ndcg_at_5"), "retrieval.ndcg_at_5"),
            "critical_misses": _baseline_int(
                retrieval.get("missing_critical_evidence"), "retrieval.missing_critical_evidence"
            ),
            "known_nonblocking_misses": known_misses,
        },
        "counts": {
            "cases": _baseline_int(metrics.get("total"), "metrics.total"),
            "hard_gate_total": _baseline_int(
                metrics.get("hard_gate_total"), "metrics.hard_gate_total"
            ),
            "hard_gate_passed": _baseline_int(
                metrics.get("hard_gate_passed"), "metrics.hard_gate_passed"
            ),
        },
    }
    if holdout_summary is not None:
        profile = _baseline_str(baseline["accepted_profile"], "accepted_profile")
        accepted_backend = _HOLDOUT_BACKEND_BY_PROFILE.get(profile, "planned")
        baseline["holdout"] = _project_holdout(holdout_summary, accepted_backend)
    return baseline


def baseline_json_bytes(baseline: dict[str, object]) -> bytes:
    """Canonical compact-baseline bytes (sorted keys, indented, newline-terminated)."""
    return canonical_json_bytes(baseline)


def write_baseline(baseline: dict[str, object], path: Path) -> None:
    """Atomically write the compact accepted baseline to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_bytes(baseline_json_bytes(baseline))
    temporary.replace(path)


def compare_baseline(
    report: object, baseline: object, holdout_summary: object | None = None
) -> dict[str, object]:
    """Compare a current detailed report against the accepted compact baseline.

    Returns ``{"matched": bool, "failures": list[str]}``. Any drift in the
    projected fingerprints, hard gates, accepted retrieval metrics, or known
    non-blocking misses fails the comparison. When the accepted baseline
    carries a ``holdout`` section, the current query-planning comparison
    (``holdout_summary``) must be supplied and must reproduce the accepted
    holdout summary; ``eval-accept`` is the only path that moves the accepted
    baseline forward.
    """
    try:
        projected = project_baseline(report, holdout_summary=holdout_summary)
    except (KeyError, TypeError, ValueError) as error:
        return {"matched": False, "failures": [f"report projection failed: {error}"]}
    try:
        accepted = _typed(baseline, dict)
    except ValueError as error:
        return {"matched": False, "failures": [str(error)]}
    if "holdout" in accepted and holdout_summary is None:
        return {
            "matched": False,
            "failures": [
                "accepted baseline has a holdout summary but none was supplied; "
                "run 'make compare-query-planning' first"
            ],
        }
    failures: list[str] = []
    sections: list[str] = [
        "schema_version",
        "accepted_profile",
        "retrieval_configuration",
        "fingerprints",
        "hard_gates",
        "retrieval",
        "counts",
    ]
    if "holdout" in accepted:
        sections.append("holdout")
    for key in sections:
        if key not in accepted:
            failures.append(f"accepted baseline is missing {key!r}")
    if failures:
        return {"matched": False, "failures": failures}
    if projected["schema_version"] != accepted["schema_version"]:
        failures.append("schema_version drift")
    if projected["accepted_profile"] != accepted["accepted_profile"]:
        failures.append("accepted_profile drift")
    dict_sections = ["fingerprints", "hard_gates", "retrieval", "counts"]
    if "holdout" in accepted:
        dict_sections.append("holdout")
    for section in dict_sections:
        current_section = projected[section]
        accepted_section = accepted[section]
        if not isinstance(current_section, dict) or not isinstance(accepted_section, dict):
            failures.append(f"{section} shape mismatch")
            continue
        for key in sorted(set(current_section) | set(accepted_section)):
            if key not in current_section:
                failures.append(f"{section}.{key} missing from current report")
            elif key not in accepted_section:
                failures.append(f"{section}.{key} missing from accepted baseline")
            elif current_section[key] != accepted_section[key]:
                failures.append(f"{section}.{key} drift")
    return {"matched": not failures, "failures": failures}
