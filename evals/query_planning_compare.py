"""Original-only vs planned query-planning comparison over two frozen datasets.

Runs the same ablation twice through the real eval harness: the development
retrieval suite (``evals/cases.yaml``) and the independent retrieval holdout
(``evals/cases-holdout.yaml``), each with ``original`` (original-only BM25)
and ``planned`` (production planned BM25 with bounded lexical variants and
weighted RRF).

The locked criteria differ by dataset (Plan 008 step 5): the development
suite requires its hard gates to pass plus hit@5/MRR/nDCG@5 not below the
original-only baseline, critical misses and duplicate evidence not above,
and no previously passing case regressing; the independent holdout — authored
blind to the planner tables — requires zero per-case critical-evidence
regression plus the same aggregate non-inferiority, without an absolute pass
bar. The overall decision promotes the planned backend only when BOTH
datasets pass; the holdout is never used to tune the planner.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from evals.execution import RANK_LIMIT, run_suite
from evals.metrics.ranking import METRIC_KEYS, case_outcomes, retrieval_metrics
from evals.models import RETRIEVAL_SUITES, load_cases_bytes
from evals.reports import build_report, write_report
from healthcare_rag.settings import Settings

COMPARISON_SCHEMA_VERSION = 2

_REPO_ROOT = Path(__file__).resolve().parents[1]

_CRITERIA_DEVELOPMENT: dict[str, str] = {
    "hard_gates": "pass",
    "hit_at_5": ">= original",
    "reciprocal_rank": ">= original",
    "ndcg_at_5": ">= original",
    "missing_critical_evidence": "<= original",
    "duplicate_evidence_rate": "<= original",
    "regressed_case_ids": "empty",
}

# Locked holdout criteria (Plan 008 step 5): the holdout was authored blind to
# the planner tables, so promotion requires NO critical-evidence regression per
# case and aggregate non-inferiority vs original-only — not an absolute pass
# bar (the holdout deliberately samples harder, out-of-distribution queries).
_CRITERIA_HOLDOUT: dict[str, str] = {
    "critical_regressed_case_ids": "empty",
    "hit_at_5": ">= original",
    "reciprocal_rank": ">= original",
    "ndcg_at_5": ">= original",
    "missing_critical_evidence": "<= original",
    "duplicate_evidence_rate": "<= original",
    "regressed_case_ids": "empty",
}


def _relative_dataset_path(dataset_path: Path) -> str:
    try:
        return str(dataset_path.resolve().relative_to(_REPO_ROOT.resolve()))
    except ValueError:
        return dataset_path.name  # never an absolute path


def _first_gold_rank(entry: dict[str, object]) -> int | None:
    """1-based rank of the first gold chunk in the ranked list, or None."""
    ranked = entry.get("ranked_ids")
    gold = entry.get("gold_ids")
    if not isinstance(ranked, list) or not isinstance(gold, list) or not gold:
        return None
    gold_set = set(gold)
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in gold_set:
            return position
    return None


def _case_ranks(reports: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    """Per-case first-gold rank per backend: ``{case_id: {backend: rank}}``."""
    ranks: dict[str, dict[str, object]] = {}
    for backend, report in reports.items():
        cases = report.get("cases")
        if not isinstance(cases, list):
            continue
        for item in cases:
            if not isinstance(item, dict):
                continue
            case_id = item.get("id")
            if not isinstance(case_id, str):
                continue
            ranks.setdefault(case_id, {})[backend] = _first_gold_rank(item)
    return ranks


def _critical_regressions(
    original_report: dict[str, object], planned_report: dict[str, object]
) -> list[str]:
    """Holdout cases whose critical evidence leaves the required top-k.

    A case regresses critically when it had zero missing critical evidence
    under original-only and at least one missing critical expectation under
    planned (top-k = ``required_top_k``, or the rank limit).
    """
    original_by_id = {str(_typed_entry(entry)["id"]): entry for entry in _cases(original_report)}
    regressed: list[str] = []
    for entry in _cases(planned_report):
        item = _typed_entry(entry)
        case_id = str(item["id"])
        original = original_by_id.get(case_id)
        if not isinstance(original, dict):
            continue
        original_missing = _case_metric(original, "missing_critical_evidence")
        planned_missing = _case_metric(item, "missing_critical_evidence")
        if original_missing == 0 and planned_missing > 0:
            regressed.append(case_id)
    return sorted(regressed)


def _cases(report: dict[str, object]) -> list[object]:
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("backend report missing cases")
    return cases


def _typed_entry(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("backend report contains a malformed case entry")
    return value


def _case_metric(entry: dict[str, object], key: str) -> int:
    metrics = entry.get("retrieval_metrics")
    if not isinstance(metrics, dict):
        return 0
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _compare_dataset(
    reports: dict[str, dict[str, object]],
    *,
    dataset_path: Path,
    dataset_bytes: bytes,
    require_hard_gates: bool,
) -> dict[str, object]:
    """Apply the locked non-inferiority criteria to one dataset's reports.

    ``require_hard_gates`` distinguishes the development suite (the accepted
    healthcare/grounding bar: hard gates must pass) from the independent
    holdout (regression + non-inferiority only, per Plan 008 step 5).
    """
    baseline_metrics = retrieval_metrics(reports["original"])
    baseline_cases = case_outcomes(reports["original"])
    critical_regressions = _critical_regressions(reports["original"], reports["planned"])
    rows: list[dict[str, object]] = []
    for backend in ("original", "planned"):
        metrics = retrieval_metrics(reports[backend])
        hard = reports[backend].get("hard_gates")
        if not isinstance(hard, dict):
            raise ValueError("backend report missing hard gates")
        outcomes = case_outcomes(reports[backend])
        regressions = sorted(
            case_id
            for case_id, baseline_passed in baseline_cases.items()
            if baseline_passed and not outcomes.get(case_id, False)
        )
        non_inferior = (
            metrics["hit_at_5"] >= baseline_metrics["hit_at_5"]
            and metrics["reciprocal_rank"] >= baseline_metrics["reciprocal_rank"]
            and metrics["ndcg_at_5"] >= baseline_metrics["ndcg_at_5"]
            and metrics["missing_critical_evidence"]
            <= baseline_metrics["missing_critical_evidence"]
            and metrics["duplicate_evidence_rate"] <= baseline_metrics["duplicate_evidence_rate"]
            and not regressions
        )
        if require_hard_gates:
            non_inferior = non_inferior and hard.get("passed") is True
        rows.append(
            {
                "backend": backend,
                "hard_gates_passed": hard.get("passed") is True,
                "non_inferior": non_inferior,
                "metrics": metrics,
                "deltas_vs_original": {
                    key: metrics[key] - baseline_metrics[key] for key in METRIC_KEYS
                },
                "regressed_case_ids": regressions,
            }
        )
    planned_row = next(row for row in rows if row["backend"] == "planned")
    promote_planned = planned_row["non_inferior"] is True
    return {
        "dataset": _relative_dataset_path(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_count": len(baseline_cases),
        "criteria": dict(_CRITERIA_DEVELOPMENT if require_hard_gates else _CRITERIA_HOLDOUT),
        "critical_regressed_case_ids": critical_regressions,
        "decision": "promote_planned" if promote_planned else "retain_original",
        "winner": "planned" if promote_planned else "original",
        "backends": rows,
        "case_ranks": _case_ranks(reports),
    }


async def _measure_dataset(
    *,
    dataset_path: Path,
    dataset_bytes: bytes,
    settings: Settings,
    output: Path,
    requested_suite: str,
) -> tuple[dict[str, object], dict[str, float]]:
    """Run original-only and planned on one dataset; return comparison + timings."""
    cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite in RETRIEVAL_SUITES]
    reports: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    for backend in ("original", "planned"):
        started = time.perf_counter()
        results, context = await run_suite(
            cases,
            settings=settings,
            backend=backend,
            rank_limit=RANK_LIMIT,
        )
        timings[backend] = (time.perf_counter() - started) * 1000 / max(len(cases), 1)
        report = build_report(
            results,
            requested_suite=requested_suite,
            dataset_path=dataset_path,
            dataset_bytes=dataset_bytes,
            backend=backend,
            profile="query-planning-comparison",
            corpus_fingerprint=context.corpus_fingerprint,
            index_fingerprint=context.index_fingerprint,
            prompt_fingerprint=context.prompt_fingerprint,
            evaluator_fingerprint=context.evaluator_fingerprint,
            source_tree_fingerprint=context.source_tree_fingerprint,
            active_revisions=context.active_revisions,
        )
        write_report(report, output / backend)
        reports[backend] = report
    comparison = _compare_dataset(
        reports,
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        require_hard_gates=requested_suite == "retrieval",
    )
    return comparison, timings


async def run_query_planning_comparison(
    *,
    output: Path,
    dataset_path: Path,
    holdout_dataset_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Measure original-only against planned on development AND holdout datasets.

    Writes canonical per-backend reports for both datasets under
    ``output/<dataset>/<backend>/`` and returns the combined comparison plus
    runtime metadata. The overall decision promotes planned only when the
    locked criteria pass on BOTH datasets.
    """
    settings = Settings()
    development_bytes = dataset_path.read_bytes()
    development, development_timings = await _measure_dataset(
        dataset_path=dataset_path,
        dataset_bytes=development_bytes,
        settings=settings,
        output=output / "development",
        requested_suite="retrieval",
    )
    holdout_bytes = holdout_dataset_path.read_bytes()
    holdout, holdout_timings = await _measure_dataset(
        dataset_path=holdout_dataset_path,
        dataset_bytes=holdout_bytes,
        settings=settings,
        output=output / "holdout",
        requested_suite="retrieval_holdout",
    )
    promote_planned = (
        development["decision"] == "promote_planned" and holdout["decision"] == "promote_planned"
    )
    comparison: dict[str, object] = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "baseline": "original",
        "decision": "promote_planned" if promote_planned else "retain_original",
        "winner": "planned" if promote_planned else "original",
        "datasets": {
            "development": development,
            "holdout": holdout,
        },
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": {
            "development": development_timings,
            "holdout": holdout_timings,
        },
        "planned_within_original_budget_x2": {
            dataset: timings["planned"] <= timings["original"] * 2
            for dataset, timings in (
                ("development", development_timings),
                ("holdout", holdout_timings),
            )
        },
    }
    return comparison, runtime


def _backend_rows(dataset: object) -> list[dict[str, object]]:
    if not isinstance(dataset, dict):
        return []
    rows = dataset.get("backends")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def write_query_planning_comparison(
    comparison: dict[str, object], runtime: dict[str, object], output: Path
) -> None:
    """Write content-safe comparison artifacts (backend IDs, metrics, case IDs only)."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (output / "runtime-metadata.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    datasets = comparison.get("datasets")
    lines = [
        "# Query-planning comparison",
        "",
        f"- Decision: {comparison['decision']}",
        f"- Winner: {comparison['winner']}",
        "",
    ]
    if isinstance(datasets, dict):
        for label in ("development", "holdout"):
            dataset = datasets.get(label)
            if not isinstance(dataset, dict):
                continue
            rows = _backend_rows(dataset)
            lines.append(f"## {label} ({dataset.get('case_count')} cases)")
            lines.append("")
            criteria = dataset.get("criteria")
            if isinstance(criteria, dict):
                lines.append(
                    "- Criteria: "
                    + "; ".join(f"{key} {value}" for key, value in sorted(criteria.items()))
                )
            critical = dataset.get("critical_regressed_case_ids")
            if isinstance(critical, list):
                lines.append(f"- Critical regressions: {critical}")
            lines.append("")
            lines.append(
                "| backend | hard gates | non-inferior | hit@5 | MRR | nDCG@5 | "
                "critical misses | regressions |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for row in rows:
                metrics = row.get("metrics")
                if not isinstance(metrics, dict):
                    continue
                regressions = row.get("regressed_case_ids")
                lines.append(
                    f"| {row.get('backend')} | {row.get('hard_gates_passed')} | "
                    f"{row.get('non_inferior')} | {metrics.get('hit_at_5')} | "
                    f"{metrics.get('reciprocal_rank')} | {metrics.get('ndcg_at_5')} | "
                    f"{metrics.get('missing_critical_evidence')} | "
                    f"{len(regressions) if isinstance(regressions, list) else '?'} |"
                )
            case_ranks = dataset.get("case_ranks")
            if isinstance(case_ranks, dict) and case_ranks:
                lines.append("")
                lines.append("Per-case first-gold rank (1-based; 'miss' when absent):")
                lines.append("")
                lines.append("| case | original | planned |")
                lines.append("| --- | --- | --- |")
                for case_id, ranks in sorted(case_ranks.items()):
                    if not isinstance(ranks, dict):
                        continue
                    original = ranks.get("original")
                    planned = ranks.get("planned")
                    lines.append(
                        f"| {case_id} | {original if original is not None else 'miss'} | "
                        f"{planned if planned is not None else 'miss'} |"
                    )
            lines.append("")
    (output / "report.md").write_text("\n".join(lines) + "\n")
