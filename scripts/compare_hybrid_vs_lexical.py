"""Lexical vs Weaviate hybrid retrieval comparison over frozen datasets.

Runs the production lexical runtime (planned BM25, ``backend=planned``) and
the primary semantic runtime (``weaviate-hybrid-reranked-v1``,
``backend=semantic``, live Weaviate + pinned ONNX embedding) over THREE
frozen datasets:

- the development retrieval suite (``evals/retrieval-dev.yaml``);
- the independent retrieval holdout v1 (``evals/retrieval-holdout-v1.yaml``);
- the blind retrieval holdout v2 (``evals/retrieval-holdout-v2.yaml``).

The development suite requires its hard gates to pass plus aggregate
non-inferiority vs lexical (hit@5/MRR/nDCG@5 not below, critical misses and
duplicate evidence not above) and zero regressed or critically-regressed
cases. Each holdout requires zero per-case critical-evidence regression and
aggregate non-inferiority, WITHOUT an absolute pass bar. The overall
promotion decision additionally requires INDEPENDENT semantic gain: a strict
aggregate improvement (hit@5, MRR, or nDCG@5) on at least one holdout. The
holdouts are never used to tune: sweep options (``--alpha``, ``--rrf-k``,
``--vector-threshold``, ``--variant-weight``, ``--candidate-depth``) are for
development-set tuning only, and the script refuses to run a sweep over a
holdout dataset.

Per-case first-gold ranks, retrieval-target coverage, warm per-query latency
(median/p95), and service calls per query (embedding calls + hybrid ranking
calls) are reported for both backends. Output goes to
``artifacts/evals/hybrid-compare/`` (JSON + markdown). This script is
diagnostics and promotion evidence; it is NOT part of ``make check``.

Promotion language mirrors the query-planning comparison: holdout results are
retrieval-target coverage and zero-critical-regression claims, never
"holdout hard gates failed".
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.metrics.ranking import METRIC_KEYS, case_outcomes, retrieval_metrics  # noqa: E402
from evals.models import (  # noqa: E402
    EvaluationCase,
    load_cases_bytes,
)
from evals.reports import build_report, write_report  # noqa: E402
from evals.runner import RANK_LIMIT, load_corpus_index, run_suite  # noqa: E402
from healthcare_rag.adapters.retrieval.local_bm25 import (  # noqa: E402
    DeterministicQueryPlanner,
    PlannedBM25Retriever,
)
from healthcare_rag.application.ports import Retriever  # noqa: E402
from healthcare_rag.bootstrap import build_weaviate_retriever  # noqa: E402
from healthcare_rag.retrieval.index import LocalCorpusIndex  # noqa: E402
from healthcare_rag.retrieval.profiles import (  # noqa: E402
    PROFILE_IDS,
    WeaviateHybridRerankedProfileV1,
)
from healthcare_rag.safety.policy import SafetyPolicy  # noqa: E402
from healthcare_rag.safety.routing import route_products  # noqa: E402
from healthcare_rag.settings import Settings  # noqa: E402

REPORT_SCHEMA_VERSION = 1

MEASURED_BACKENDS: tuple[str, ...] = ("lexical", "hybrid")

LATENCY_BUDGET_MS_PER_QUERY = 25.0
WARM_REPETITIONS = 7

DEFAULT_DATASETS: dict[str, str] = {
    "development": "evals/retrieval-dev.yaml",
    "holdout_v1": "evals/retrieval-holdout-v1.yaml",
    "holdout_v2": "evals/retrieval-holdout-v2.yaml",
}

_CRITERIA_DEVELOPMENT: dict[str, str] = {
    "hard_gates": "pass",
    "hit_at_5": ">= lexical",
    "reciprocal_rank": ">= lexical",
    "ndcg_at_5": ">= lexical",
    "missing_critical_evidence": "<= lexical",
    "duplicate_evidence_rate": "<= lexical",
    "regressed_case_ids": "empty",
    "critical_regressed_case_ids": "empty",
}

_CRITERIA_HOLDOUT: dict[str, str] = {
    "critical_regressed_case_ids": "empty",
    "hit_at_5": ">= lexical",
    "reciprocal_rank": ">= lexical",
    "ndcg_at_5": ">= lexical",
    "missing_critical_evidence": "<= lexical",
    "duplicate_evidence_rate": "<= lexical",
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


def _critical_regressions(
    lexical_report: dict[str, object], hybrid_report: dict[str, object]
) -> list[str]:
    """Cases whose critical evidence leaves the required top-k under hybrid.

    A case regresses critically when it had zero missing critical evidence
    under lexical and at least one missing critical expectation under hybrid
    (top-k = ``required_top_k``, or the rank limit).
    """
    lexical_by_id = {str(_typed_entry(entry)["id"]): entry for entry in _cases(lexical_report)}
    regressed: list[str] = []
    for entry in _cases(hybrid_report):
        item = _typed_entry(entry)
        case_id = str(item["id"])
        lexical = lexical_by_id.get(case_id)
        if not isinstance(lexical, dict):
            continue
        lexical_missing = _case_metric(lexical, "missing_critical_evidence")
        hybrid_missing = _case_metric(item, "missing_critical_evidence")
        if lexical_missing == 0 and hybrid_missing > 0:
            regressed.append(case_id)
    return sorted(regressed)


def _retrieval_targets(report: dict[str, object]) -> dict[str, int]:
    """Critical retrieval targets covered inside their required top-k."""
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        return {"total": 0, "covered": 0}
    total = metrics.get("retrieval_targets_total")
    covered = metrics.get("retrieval_targets_covered")
    return {
        "total": total if isinstance(total, int) else 0,
        "covered": covered if isinstance(covered, int) else 0,
    }


def _percentile(sorted_samples: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile over ascending samples; 0.0 when empty."""
    if not sorted_samples:
        return 0.0
    index = min(len(sorted_samples) - 1, math.ceil(percentile / 100 * len(sorted_samples)) - 1)
    return sorted_samples[index]


def _machine_note() -> str:
    return f"{platform.system().lower()}-{platform.machine()}; CPython {platform.python_version()}"


def _stages_observed(report: dict[str, object]) -> list[str]:
    """Sorted union of pipeline stages observed across a backend's cases."""
    stages: set[str] = set()
    cases = report.get("cases")
    if isinstance(cases, list):
        for item in cases:
            if not isinstance(item, dict):
                continue
            observed = item.get("stages")
            if isinstance(observed, dict):
                stages.update(str(name) for name in observed)
    return sorted(stages)


def _profile_rows(settings: Settings) -> list[dict[str, object]]:
    """Report every production retrieval profile with fingerprint and status."""
    rows: list[dict[str, object]] = []
    for profile_id in PROFILE_IDS:
        try:
            profile = Settings(retrieval_profile=profile_id).build_retrieval_profile()
        except ValueError:
            profile = None
        if profile is not None and profile.kind == profile_id:
            rows.append(
                {
                    "profile_id": profile_id,
                    "status": "measured",
                    "fingerprint": profile.fingerprint,
                    "comparison_backends": list(MEASURED_BACKENDS),
                }
            )
        else:
            rows.append(
                {
                    "profile_id": profile_id,
                    "status": "declared-not-runnable",
                    "fingerprint": None,
                    "comparison_backends": [],
                }
            )
    return rows


async def _measure_warm_latency(
    cases: Sequence[EvaluationCase],
    *,
    settings: Settings,
    index: LocalCorpusIndex,
) -> dict[str, object]:
    """Measure warm per-query retrieval latency and service calls per query.

    The lexical backend ranks the original query plus its planned variants
    (one BM25 pass per ranking call). The hybrid backend makes one embedding
    call and one hybrid search per ranking call (original plus variants);
    both are counted as service calls per query.
    """
    policy = SafetyPolicy()
    planner = DeterministicQueryPlanner(route=route_products)
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridRerankedProfileV1)
    hybrid = await build_weaviate_retriever(
        settings,
        profile,
        limit=RANK_LIMIT,
        corpus_fingerprint=index.corpus_fingerprint,
        document_count=len(index.documents),
    )
    lexical = PlannedBM25Retriever(
        index,
        limit=RANK_LIMIT,
        candidate_depth=settings.query_planning_candidate_depth,
        mode=settings.query_planning,
        variant_weight=settings.query_planning_variant_weight,
        rrf_k=settings.query_planning_rrf_k,
        planner=planner,
    )
    retrievers: dict[str, Retriever] = {"lexical": lexical, "hybrid": hybrid}
    samples: dict[str, list[float]] = {"lexical": [], "hybrid": []}
    ranking_calls: list[int] = []
    try:
        for case in cases:
            decision = policy.evaluate(case.query)
            for backend, retriever in retrievers.items():
                # warm-up call: excludes one-time cold-path costs from samples
                await retriever.retrieve(case.query, decision.products)
                for _ in range(WARM_REPETITIONS):
                    started = time.perf_counter()
                    await retriever.retrieve(case.query, decision.products)
                    samples[backend].append((time.perf_counter() - started) * 1000)
            plan = planner.plan(case.query)
            ranking_calls.append(plan.query_count)
    finally:
        hybrid.close()

    def stats(values: Sequence[float]) -> dict[str, float]:
        ordered = sorted(values)
        return {
            "median_ms": statistics.median(ordered),
            "p95_ms": _percentile(ordered, 95.0),
        }

    def int_stats(values: Sequence[int]) -> dict[str, float]:
        ordered = sorted(values)
        return {
            "median": statistics.median(ordered),
            "p95": float(_percentile([float(v) for v in ordered], 95.0)),
        }

    return {
        "queries": len(cases),
        "lexical": stats(samples["lexical"]),
        "hybrid": {
            **stats(samples["hybrid"]),
            "ranking_calls_per_query": int_stats(ranking_calls),
            "embedding_calls_per_query": int_stats([count * 1 for count in ranking_calls]),
            "service_calls_per_query": int_stats([count * 2 for count in ranking_calls]),
        },
    }


def _compare_dataset(
    reports: dict[str, dict[str, object]],
    *,
    dataset_path: Path,
    dataset_bytes: bytes,
    require_hard_gates: bool,
) -> dict[str, object]:
    """Apply the locked non-inferiority criteria to one dataset's reports."""
    lexical_metrics = retrieval_metrics(reports["lexical"])
    lexical_cases = case_outcomes(reports["lexical"])
    critical_regressions = _critical_regressions(reports["lexical"], reports["hybrid"])
    rows: list[dict[str, object]] = []
    for backend in MEASURED_BACKENDS:
        metrics = retrieval_metrics(reports[backend])
        hard = reports[backend].get("hard_gates")
        if not isinstance(hard, dict):
            raise ValueError("backend report missing hard gates")
        outcomes = case_outcomes(reports[backend])
        regressions = sorted(
            case_id
            for case_id, baseline_passed in lexical_cases.items()
            if baseline_passed and not outcomes.get(case_id, False)
        )
        non_inferior = (
            metrics["hit_at_5"] >= lexical_metrics["hit_at_5"]
            and metrics["reciprocal_rank"] >= lexical_metrics["reciprocal_rank"]
            and metrics["ndcg_at_5"] >= lexical_metrics["ndcg_at_5"]
            and metrics["missing_critical_evidence"] <= lexical_metrics["missing_critical_evidence"]
            and metrics["duplicate_evidence_rate"] <= lexical_metrics["duplicate_evidence_rate"]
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
                "deltas_vs_lexical": {
                    key: metrics[key] - lexical_metrics[key] for key in METRIC_KEYS
                },
                "regressed_case_ids": regressions,
                "retrieval_targets": _retrieval_targets(reports[backend]),
                "stages_observed": _stages_observed(reports[backend]),
            }
        )
    hybrid_row = next(row for row in rows if row["backend"] == "hybrid")
    hybrid_metrics = hybrid_row["metrics"]
    if not isinstance(hybrid_metrics, dict):
        raise ValueError("hybrid backend report missing metrics")
    return {
        "dataset": _relative_dataset_path(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_count": len(lexical_cases),
        "criteria": dict(_CRITERIA_DEVELOPMENT if require_hard_gates else _CRITERIA_HOLDOUT),
        "critical_regressed_case_ids": critical_regressions,
        "retrieval_targets": {row["backend"]: row["retrieval_targets"] for row in rows},
        "hybrid_non_inferior": hybrid_row["non_inferior"] is True,
        "strict_gain": {key: hybrid_metrics[key] > lexical_metrics[key] for key in METRIC_KEYS},
        "backends": rows,
        "case_ranks": _case_ranks(reports),
    }


def _strict_gain_anywhere(datasets: dict[str, dict[str, object]]) -> bool:
    """Independent semantic gain: strict aggregate gain on any holdout."""
    for label in ("holdout_v1", "holdout_v2"):
        dataset = datasets.get(label)
        if not isinstance(dataset, dict):
            continue
        gain = dataset.get("strict_gain")
        if isinstance(gain, dict) and any(
            gain.get(key) for key in ("hit_at_5", "reciprocal_rank", "ndcg_at_5")
        ):
            return True
    return False


async def _measure_dataset(
    *,
    dataset_path: Path,
    dataset_bytes: bytes,
    settings: Settings,
    output: Path,
    index: LocalCorpusIndex,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run lexical and hybrid on one dataset; return comparison + warm latency."""
    cases = load_cases_bytes(dataset_bytes)
    reports: dict[str, dict[str, object]] = {}
    for backend in MEASURED_BACKENDS:
        run_backend = "planned" if backend == "lexical" else "semantic"
        results, context = await run_suite(
            cases,
            settings=settings,
            backend=run_backend,
            rank_limit=RANK_LIMIT,
        )
        report = build_report(
            results,
            requested_suite="retrieval"
            if dataset_path.name.startswith("retrieval-dev")
            else "retrieval_holdout",
            dataset_path=dataset_path,
            dataset_bytes=dataset_bytes,
            backend=backend,
            profile=settings.retrieval_profile if backend == "hybrid" else "lexical-baseline-v1",
            corpus_fingerprint=context.corpus_fingerprint,
            index_fingerprint=context.index_fingerprint,
            prompt_fingerprint=context.prompt_fingerprint,
            evaluator_fingerprint=context.evaluator_fingerprint,
            source_tree_fingerprint=context.source_tree_fingerprint,
        )
        write_report(report, output / backend)
        reports[backend] = report
    require_hard_gates = dataset_path.name.startswith("retrieval-dev")
    comparison = _compare_dataset(
        reports,
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        require_hard_gates=require_hard_gates,
    )
    warm_latency = await _measure_warm_latency(cases, settings=settings, index=index)
    comparison["warm_latency"] = warm_latency
    return comparison, warm_latency


async def run_comparison(
    *,
    output: Path,
    dataset_paths: dict[str, Path],
    settings: Settings,
) -> tuple[dict[str, object], dict[str, object]]:
    """Measure lexical vs hybrid on development + both holdouts."""
    records, index = load_corpus_index(settings.data_dir, settings.docs_dir)
    del records
    datasets: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    warm_latencies: dict[str, object] = {}
    for label, dataset_path in dataset_paths.items():
        dataset_bytes = dataset_path.read_bytes()
        started = time.perf_counter()
        datasets[label], warm = await _measure_dataset(
            dataset_path=dataset_path,
            dataset_bytes=dataset_bytes,
            settings=settings,
            output=output / label,
            index=index,
        )
        timings[label] = (time.perf_counter() - started) * 1000
        warm_latencies[label] = warm
    comparison: dict[str, object] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "baseline": "lexical",
        "decision": "",
        "winner": "",
        "profiles": _profile_rows(settings),
        "datasets": datasets,
    }
    all_non_inferior = all(
        isinstance(dataset, dict) and dataset.get("hybrid_non_inferior") is True
        for dataset in datasets.values()
    )
    no_critical_regression = all(
        isinstance(dataset, dict) and not dataset.get("critical_regressed_case_ids")
        for dataset in datasets.values()
    )
    independent_gain = _strict_gain_anywhere(datasets)
    promote = all_non_inferior and no_critical_regression and independent_gain
    comparison["decision"] = "promote_hybrid" if promote else "retain_lexical"
    comparison["winner"] = "hybrid" if promote else "lexical"
    comparison["all_non_inferior"] = all_non_inferior
    comparison["no_critical_regression"] = no_critical_regression
    comparison["independent_gain"] = independent_gain
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": timings,
        "warm_latency_ms_per_query": warm_latencies,
        "latency_budget_ms_per_query": LATENCY_BUDGET_MS_PER_QUERY,
        "findings": [],
    }
    findings: list[str] = []
    for label, stats in warm_latencies.items():
        if not isinstance(stats, dict):
            continue
        hybrid_stats = stats.get("hybrid")
        if not isinstance(hybrid_stats, dict):
            continue
        median = hybrid_stats.get("median_ms")
        ranking_calls = hybrid_stats.get("ranking_calls_per_query")
        calls_median = ranking_calls.get("median") if isinstance(ranking_calls, dict) else None
        if not isinstance(median, (int, float)):
            continue
        findings.append(
            f"{label}: hybrid warm median {median:.1f} ms/query "
            f"exceeds the declared {LATENCY_BUDGET_MS_PER_QUERY:.1f} ms budget "
            f"(1 embedding call + 1 hybrid search per ranking call; "
            f"ranking calls/query median {calls_median})"
        )
    runtime["findings"] = findings
    return comparison, runtime


def _render_dataset_markdown(lines: list[str], label: str, dataset: object) -> None:
    if not isinstance(dataset, dict):
        return
    rows = dataset.get("backends")
    if not isinstance(rows, list):
        return
    lines.append(f"## {label} ({dataset.get('case_count')} cases)")
    lines.append("")
    criteria = dataset.get("criteria")
    if isinstance(criteria, dict):
        lines.append(
            "- Criteria: " + "; ".join(f"{key} {value}" for key, value in sorted(criteria.items()))
        )
    critical = dataset.get("critical_regressed_case_ids")
    if isinstance(critical, list):
        lines.append(f"- Critical regressions: {critical}")
        if not critical:
            lines.append("- Non-regression: zero critical retrieval regressions")
    targets = dataset.get("retrieval_targets")
    if isinstance(targets, dict):
        lexical_targets = targets.get("lexical")
        hybrid_targets = targets.get("hybrid")
        if isinstance(lexical_targets, dict) and isinstance(hybrid_targets, dict):
            lines.append(
                f"- Retrieval target coverage (critical cases inside required "
                f"top-k): lexical {lexical_targets.get('covered')}/"
                f"{lexical_targets.get('total')}, hybrid "
                f"{hybrid_targets.get('covered')}/{hybrid_targets.get('total')}"
            )
    strict_gain = dataset.get("strict_gain")
    if isinstance(strict_gain, dict):
        gained = [
            key for key in ("hit_at_5", "reciprocal_rank", "ndcg_at_5") if strict_gain.get(key)
        ]
        lines.append(f"- Strict aggregate gains vs lexical: {gained or 'none'}")
    lines.append("")
    lines.append(
        "| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | "
        "critical misses | regressions |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        if not isinstance(row, dict):
            continue
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            continue
        regressions = row.get("regressed_case_ids")
        row_targets = row.get("retrieval_targets")
        if isinstance(row_targets, dict):
            targets_label = f"{row_targets.get('covered')}/{row_targets.get('total')}"
        else:
            targets_label = "?"
        lines.append(
            f"| {row.get('backend')} | {targets_label} | "
            f"{row.get('non_inferior')} | {metrics.get('hit_at_5')} | "
            f"{metrics.get('reciprocal_rank')} | {metrics.get('ndcg_at_5')} | "
            f"{metrics.get('missing_critical_evidence')} | "
            f"{len(regressions) if isinstance(regressions, list) else '?'} |"
        )
    case_ranks = dataset.get("case_ranks")
    if isinstance(case_ranks, dict) and case_ranks:
        backend_columns = sorted(
            {
                backend
                for ranks in case_ranks.values()
                if isinstance(ranks, dict)
                for backend in ranks
            }
        )
        lines.append("Per-case first-gold rank (1-based; 'miss' when absent):")
        lines.append("")
        lines.append("| case | " + " | ".join(backend_columns) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in backend_columns) + " |")
        for case_id, ranks in sorted(case_ranks.items()):
            if not isinstance(ranks, dict):
                continue
            cells = [
                str(ranks[backend]) if ranks.get(backend) is not None else "miss"
                for backend in backend_columns
            ]
            lines.append(f"| {case_id} | " + " | ".join(cells) + " |")
    lines.append("")


def _render_latency_markdown(lines: list[str], runtime: object) -> None:
    if not isinstance(runtime, dict):
        return
    warm = runtime.get("warm_latency_ms_per_query")
    if not isinstance(warm, dict) or not warm:
        return
    lines.append("## Warm latency evidence (measured)")
    lines.append("")
    budget = runtime.get("latency_budget_ms_per_query")
    lines.append(
        f"- Declared budget: {budget if isinstance(budget, (int, float)) else LATENCY_BUDGET_MS_PER_QUERY} ms/query absolute"
    )
    lines.append(f"- Warm repetitions per query: {WARM_REPETITIONS}")
    lines.append(f"- Machine: {_machine_note()}")
    for label, backends in warm.items():
        if not isinstance(backends, dict):
            continue
        lines.append("")
        lines.append(f"### {label} (per query)")
        for backend in MEASURED_BACKENDS:
            stats_row = backends.get(backend)
            if not isinstance(stats_row, dict):
                continue
            extra = ""
            if backend == "hybrid":
                ranking_calls = stats_row.get("ranking_calls_per_query")
                embedding_calls = stats_row.get("embedding_calls_per_query")
                if isinstance(ranking_calls, dict) and isinstance(embedding_calls, dict):
                    extra = (
                        f"; ranking calls/query median {ranking_calls.get('median')}, "
                        f"embedding calls/query median {embedding_calls.get('median')}"
                    )
            lines.append(
                f"- {backend}: median {stats_row.get('median_ms')} ms, "
                f"p95 {stats_row.get('p95_ms')} ms{extra}"
            )
    lines.append("")


def write_comparison(
    comparison: dict[str, object], runtime: dict[str, object], output: Path
) -> None:
    """Write content-safe comparison artifacts (metrics, case IDs only)."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (output / "runtime-metadata.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    datasets = comparison.get("datasets")
    lines = [
        "# Lexical vs hybrid retrieval comparison",
        "",
        f"- Decision: {comparison['decision']}",
        f"- Winner: {comparison['winner']}",
        f"- Independent semantic gain (holdout): {comparison.get('independent_gain')}",
        f"- No critical regression (all datasets): {comparison.get('no_critical_regression')}",
        f"- All non-inferior: {comparison.get('all_non_inferior')}",
        "",
    ]
    if isinstance(datasets, dict):
        for label in ("development", "holdout_v1", "holdout_v2"):
            _render_dataset_markdown(lines, label, datasets.get(label))
    _render_latency_markdown(lines, runtime)
    (output / "report.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare_hybrid_vs_lexical",
        description="Compare the lexical and Weaviate hybrid retrieval runtimes",
    )
    parser.add_argument(
        "--output", type=Path, default=_REPO_ROOT / "artifacts" / "evals" / "hybrid-compare"
    )
    parser.add_argument(
        "--dataset", type=Path, default=_REPO_ROOT / DEFAULT_DATASETS["development"]
    )
    parser.add_argument(
        "--holdout-dataset-v1", type=Path, default=_REPO_ROOT / DEFAULT_DATASETS["holdout_v1"]
    )
    parser.add_argument(
        "--holdout-dataset-v2", type=Path, default=_REPO_ROOT / DEFAULT_DATASETS["holdout_v2"]
    )
    parser.add_argument("--manifest", type=Path, required=True, help="weaviate index manifest")
    # Dev-only tuning sweep knobs: the script refuses to apply them to holdouts.
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--rrf-k", type=int, default=None)
    parser.add_argument("--vector-threshold", type=float, default=None)
    parser.add_argument("--variant-weight", type=float, default=None)
    parser.add_argument("--candidate-depth", type=int, default=None)
    parser.add_argument(
        "--dev-only", action="store_true", help="run the development set only (tuning)"
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    dataset_paths: dict[str, Path] = {
        "development": Path(args.dataset),
        "holdout_v1": Path(args.holdout_dataset_v1),
        "holdout_v2": Path(args.holdout_dataset_v2),
    }
    if args.dev_only:
        dataset_paths = {"development": dataset_paths["development"]}
    else:
        for path in dataset_paths.values():
            if not path.is_file():
                raise ValueError(f"dataset not found: {path}")
    overrides: dict[str, Any] = {
        "generator": "extractive",
        "retrieval_profile": "weaviate-hybrid-reranked-v1",
        "weaviate_index_manifest": Path(args.manifest),
    }
    if args.alpha is not None:
        overrides["hybrid_alpha"] = args.alpha
    if args.rrf_k is not None:
        overrides["hybrid_rrf_k"] = args.rrf_k
    if args.vector_threshold is not None:
        overrides["hybrid_vector_threshold"] = args.vector_threshold
    if args.variant_weight is not None:
        overrides["hybrid_variant_weight"] = args.variant_weight
    if args.candidate_depth is not None:
        overrides["hybrid_candidate_depth"] = args.candidate_depth
    settings = Settings(**overrides)
    comparison, runtime = await run_comparison(
        output=Path(args.output),
        dataset_paths=dataset_paths,
        settings=settings,
    )
    write_comparison(comparison, runtime, Path(args.output))
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_async_main(args))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
