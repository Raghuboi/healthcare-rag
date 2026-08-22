"""Original-only vs planned query-planning comparison over the frozen case set.

Runs the same frozen retrieval suite twice through the real eval harness:
``original`` (original-only BM25) and ``planned`` (production planned BM25
with bounded lexical variants and weighted RRF). Aggregation and the locked
non-inferiority criteria are identical to ``evals.retriever_compare``: hard
gates pass, hit@5/MRR/nDCG@5 not below the original-only baseline, critical
misses and duplicate evidence not above, and no previously passing case
regresses. Promotion is decided only by this real final measurement.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from evals.execution import RANK_LIMIT, run_suite
from evals.models import Suite, load_cases_bytes
from evals.reports import build_report, write_report
from evals.retriever_compare import _case_outcomes, _retrieval_metrics
from healthcare_rag.settings import Settings

_METRIC_KEYS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "recall_at_5",
    "recall_at_10",
    "reciprocal_rank",
    "ndcg_at_5",
    "ndcg_at_10",
    "duplicate_evidence_rate",
    "missing_critical_evidence",
)


async def run_query_planning_comparison(
    *,
    output: Path,
    dataset_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Measure original-only against planned and write canonical per-backend reports."""
    settings = Settings()
    dataset_bytes = dataset_path.read_bytes()
    cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite is Suite.RETRIEVAL]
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
            requested_suite="retrieval",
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

    baseline_metrics = _retrieval_metrics(reports["original"])
    baseline_cases = _case_outcomes(reports["original"])
    rows: list[dict[str, object]] = []
    for backend in ("original", "planned"):
        metrics = _retrieval_metrics(reports[backend])
        hard = reports[backend].get("hard_gates")
        if not isinstance(hard, dict):
            raise ValueError("backend report missing hard gates")
        outcomes = _case_outcomes(reports[backend])
        regressions = sorted(
            case_id
            for case_id, baseline_passed in baseline_cases.items()
            if baseline_passed and not outcomes.get(case_id, False)
        )
        non_inferior = (
            hard.get("passed") is True
            and metrics["hit_at_5"] >= baseline_metrics["hit_at_5"]
            and metrics["reciprocal_rank"] >= baseline_metrics["reciprocal_rank"]
            and metrics["ndcg_at_5"] >= baseline_metrics["ndcg_at_5"]
            and metrics["missing_critical_evidence"]
            <= baseline_metrics["missing_critical_evidence"]
            and metrics["duplicate_evidence_rate"] <= baseline_metrics["duplicate_evidence_rate"]
            and not regressions
        )
        rows.append(
            {
                "backend": backend,
                "hard_gates_passed": hard.get("passed") is True,
                "non_inferior": non_inferior,
                "metrics": metrics,
                "deltas_vs_original": {
                    key: metrics[key] - baseline_metrics[key] for key in _METRIC_KEYS
                },
                "regressed_case_ids": regressions,
            }
        )
    planned_row = next(row for row in rows if row["backend"] == "planned")
    promote_planned = planned_row["non_inferior"] is True
    comparison = {
        "schema_version": 1,
        "baseline": "original",
        "decision": "promote_planned" if promote_planned else "retain_original",
        "winner": "planned" if promote_planned else "original",
        "criteria": {
            "hard_gates": "pass",
            "hit_at_5": ">= original",
            "reciprocal_rank": ">= original",
            "ndcg_at_5": ">= original",
            "missing_critical_evidence": "<= original",
            "duplicate_evidence_rate": "<= original",
            "regressed_case_ids": "empty",
        },
        "backends": rows,
    }
    runtime = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": timings,
        "planned_within_original_budget_x2": timings["planned"] <= timings["original"] * 2,
    }
    return comparison, runtime


def write_query_planning_comparison(
    comparison: dict[str, object], runtime: dict[str, object], output: Path
) -> None:
    """Write content-safe comparison artifacts (backend IDs, metrics, case IDs only)."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (output / "runtime-metadata.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# Query-planning comparison",
        "",
        f"- Decision: {comparison['decision']}",
        f"- Winner: {comparison['winner']}",
        "",
        "| backend | hard gates | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = comparison.get("backends")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
                continue
            metrics = row["metrics"]
            regressions = row.get("regressed_case_ids")
            lines.append(
                f"| {row.get('backend')} | {row.get('hard_gates_passed')} | "
                f"{row.get('non_inferior')} | {metrics.get('hit_at_5')} | "
                f"{metrics.get('reciprocal_rank')} | {metrics.get('ndcg_at_5')} | "
                f"{metrics.get('missing_critical_evidence')} | "
                f"{len(regressions) if isinstance(regressions, list) else '?'} |"
            )
    (output / "report.md").write_text("\n".join(lines) + "\n")
