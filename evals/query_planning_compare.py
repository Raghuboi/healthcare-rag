"""Original-only vs planned query-planning comparison over two frozen datasets.

Runs the same ablation twice through the real eval harness: the development
retrieval suite (``evals/cases.yaml``) and the independent RETRIEVAL-ONLY
holdout (``evals/cases-holdout.yaml``), each with ``original`` (original-only
BM25) and ``planned`` (production planned BM25 with bounded lexical variants
and weighted RRF).

The locked criteria differ by dataset: the development suite requires its
hard gates to pass plus hit@5/MRR/nDCG@5 not below the original-only
baseline, critical misses and duplicate evidence not above, and no
previously passing case regressing; the independent holdout — authored
blind to the planner tables and carrying NO application dispositions —
requires zero per-case critical-evidence regression plus the same aggregate
non-inferiority, without an absolute pass bar. The overall decision
promotes the planned backend only when BOTH datasets pass; the holdout is
never used to tune the planner.

Reports use retrieval-target terminology, never "holdout hard gates
failed": the holdout's 6 critical retrieval targets are reported as
``covered/total`` inside their required top-k (3/6 today), and promotion
language is "zero critical retrieval regressions" + aggregate
non-inferiority.

Profiles are NOT hardcoded: the comparison instantiates the production
retrieval-profile factory (``Settings.build_retrieval_profile``) and
reports every profile in the production vocabulary
(``healthcare_rag.retrieval.profiles.PROFILE_IDS``) with its fingerprint and
status. Two profiles exist today: ``lexical-baseline-v1`` (measured under
both comparison backends — the ``original`` kill-switch without query
planning and the accepted ``planned`` backend) and
``weaviate-hybrid-reranked-v1`` (declared, not runnable until a Weaviate
adapter lands in F009; reported as ``declared-not-runnable``, never
measured). Each measured backend row also reports the pipeline stages
observed per case, so profile AND stage coverage are explicit rather than
implicit.

Warm-latency promotion evidence: each dataset's
retrieval queries are re-run warm ``WARM_REPETITIONS`` times per backend and
the per-query medians/p95s, planned variant counts, and ranking-call counts
are reported with the declared budget (absolute ms and relative-to-original
factor). Latency is evidence, not a veto: the decision logic is unchanged;
a budget violation is recorded as a finding in the report.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from evals.metrics.ranking import METRIC_KEYS, case_outcomes, retrieval_metrics
from evals.models import RETRIEVAL_SUITES, EvaluationCase, load_cases_bytes
from evals.reports import build_report, write_report
from evals.runner import RANK_LIMIT, load_corpus_index, run_suite
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    LocalBM25Retriever,
    PlannedBM25Retriever,
)
from healthcare_rag.application.ports import Retriever
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.profiles import PROFILE_IDS
from healthcare_rag.retrieval.query_planning import planner_sha256
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings

COMPARISON_SCHEMA_VERSION = 3

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: Comparison backends, in report order. ``original`` is the kill-switch
#: retriever without query planning; ``planned`` is the accepted planned
#: BM25 runtime. Both instantiate the accepted production lexical profile.
MEASURED_BACKENDS: tuple[str, ...] = ("original", "planned")

#: Declared warm-latency promotion budget (measured evidence, not a veto).
#: A violation is reported as a finding in the comparison report; the
#: promote_planned decision logic is intentionally unchanged. The absolute
#: ceiling is the primary bound; the factor accounts for planned ranking the
#: original plus up to three variants (up to 4x the ranking work by design).
LATENCY_BUDGET_MS_PER_QUERY = 25.0
LATENCY_BUDGET_FACTOR_VS_ORIGINAL = 3.0
WARM_REPETITIONS = 7

_CRITERIA_DEVELOPMENT: dict[str, str] = {
    "hard_gates": "pass",
    "hit_at_5": ">= original",
    "reciprocal_rank": ">= original",
    "ndcg_at_5": ">= original",
    "missing_critical_evidence": "<= original",
    "duplicate_evidence_rate": "<= original",
    "regressed_case_ids": "empty",
}

# Locked holdout criteria: the holdout was authored blind to the planner
# tables, so promotion requires NO critical-evidence regression per case and
# aggregate non-inferiority vs original-only — not an absolute pass bar (the
# holdout deliberately samples harder, out-of-distribution queries).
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


def _retriever_factories(index: LocalCorpusIndex, settings: Settings) -> dict[str, Retriever]:
    """Instantiate one retriever per measured comparison backend.

    ``original`` is the kill-switch retriever without query planning;
    ``planned`` is the accepted planned-BM25 runtime built from the
    production settings exactly as the runtime builds it. Backends come
    from :data:`MEASURED_BACKENDS`, never from hardcoded call sites.
    """
    planner = DeterministicQueryPlanner(route=route_products)
    return {
        "original": LocalBM25Retriever(index, limit=RANK_LIMIT),
        "planned": PlannedBM25Retriever(
            index,
            limit=RANK_LIMIT,
            candidate_depth=settings.query_planning_candidate_depth,
            mode=settings.query_planning,
            variant_weight=settings.query_planning_variant_weight,
            rrf_k=settings.query_planning_rrf_k,
            planner=planner,
        ),
    }


def _profile_rows() -> list[dict[str, object]]:
    """Report every production retrieval profile with fingerprint and status.

    The comparison instantiates the production profile factory
    (``Settings.build_retrieval_profile``) for each id in the production
    vocabulary (``healthcare_rag.retrieval.profiles.PROFILE_IDS``). The
    accepted lexical profile is measured under the comparison backends; the
    weaviate profile is runnable (built by the factory) but is not part of
    this query-planning comparison, so it is reported as ``runnable`` with
    no comparison backends and is never measured or implied to be.
    """
    rows: list[dict[str, object]] = []
    for profile_id in PROFILE_IDS:
        try:
            profile = Settings(retrieval_profile=profile_id).build_retrieval_profile()
        except ValueError:
            profile = None
        if profile is not None and profile.kind == profile_id:
            status = "measured" if profile_id == "lexical-baseline-v1" else "runnable"
            rows.append(
                {
                    "profile_id": profile_id,
                    "status": status,
                    "fingerprint": profile.fingerprint,
                    "comparison_backends": list(MEASURED_BACKENDS) if status == "measured" else [],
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


async def _measure_warm_latency(
    cases: Sequence[EvaluationCase],
    *,
    settings: Settings,
    index: LocalCorpusIndex,
) -> dict[str, object]:
    """Measure warm per-query retrieval latency for both backends.

    Each retrieval query runs against a warm retriever ``WARM_REPETITIONS``
    times after a warm-up call; samples are per-query milliseconds. Median
    and p95 are reported per backend, plus the deterministic variant and
    ranking-call counts for the planned backend (the original query is
    always ranked first, so ranking calls = 1 + accepted variants). Policy
    routing runs on the untouched query exactly as the eval path does.
    """
    policy = SafetyPolicy()
    planner = DeterministicQueryPlanner(route=route_products)
    retrievers: dict[str, Retriever] = _retriever_factories(index, settings)
    samples: dict[str, list[float]] = {"original": [], "planned": []}
    variants: list[int] = []
    ranking_calls: list[int] = []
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
        variants.append(len(plan.variants))
        ranking_calls.append(plan.query_count)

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
        "original": stats(samples["original"]),
        "planned": {
            **stats(samples["planned"]),
            "variants_per_query": int_stats(variants),
            "ranking_calls_per_query": int_stats(ranking_calls),
        },
    }


def _typed_warm_latency(value: object) -> dict[str, object]:
    """Narrow the measured per-dataset latency stats (fail closed otherwise)."""
    if not isinstance(value, dict):
        raise ValueError("comparison dataset is missing warm_latency stats")
    return value


def _typed_latency_stats(value: object, backend: str) -> dict[str, object]:
    """Narrow one backend's latency stats row (fail closed otherwise)."""
    if not isinstance(value, dict):
        raise ValueError(f"warm_latency stats missing backend {backend!r}")
    row = value.get(backend)
    if not isinstance(row, dict):
        raise ValueError(f"warm_latency stats missing backend {backend!r}")
    return row


def _latency_metric(stats: dict[str, object], key: str) -> float:
    """Extract one measured latency stat, failing closed on shape drift."""
    value = stats.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"warm_latency {key} is missing or invalid")
    return float(value)


def _latency_block(
    datasets: dict[str, dict[str, object]],
    *,
    warm_repetitions: int,
) -> dict[str, object]:
    """Assemble the declared-budget latency evidence block.

    ``budget_exceeded`` and ``findings`` are recorded per dataset; they are
    evidence, never a veto on the promote_planned decision.
    """
    findings: list[str] = []
    block_datasets: dict[str, object] = {}
    for label, stats in datasets.items():
        original = _typed_latency_stats(stats, "original")
        planned = _typed_latency_stats(stats, "planned")
        original_median = _latency_metric(original, "median_ms")
        planned_median = _latency_metric(planned, "median_ms")
        exceeded_absolute = planned_median > LATENCY_BUDGET_MS_PER_QUERY
        exceeded_factor = planned_median > original_median * LATENCY_BUDGET_FACTOR_VS_ORIGINAL
        exceeded = exceeded_absolute or exceeded_factor
        if exceeded_absolute:
            findings.append(
                f"{label}: planned warm median {planned_median:.1f} ms/query exceeds the "
                f"declared absolute budget {LATENCY_BUDGET_MS_PER_QUERY:.1f} ms"
            )
        if exceeded_factor:
            findings.append(
                f"{label}: planned warm median {planned_median:.1f} ms/query exceeds "
                f"{LATENCY_BUDGET_FACTOR_VS_ORIGINAL:.1f}x original ({original_median:.1f} ms)"
            )
        if not exceeded:
            findings.append(
                f"{label}: planned warm median {planned_median:.1f} ms/query within budget "
                f"({LATENCY_BUDGET_MS_PER_QUERY:.1f} ms absolute; "
                f"{planned_median / original_median:.2f}x vs original {original_median:.1f} ms)"
            )
        block_datasets[label] = {**stats, "budget_exceeded": exceeded}
    return {
        "schema_version": 1,
        "budget_ms_per_query": LATENCY_BUDGET_MS_PER_QUERY,
        "budget_factor_vs_original": LATENCY_BUDGET_FACTOR_VS_ORIGINAL,
        "planner_fingerprint": planner_sha256(),
        "warm_repetitions": warm_repetitions,
        "machine": _machine_note(),
        "datasets": block_datasets,
        "findings": findings,
    }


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
    holdout (regression + non-inferiority only).
    """
    baseline_metrics = retrieval_metrics(reports["original"])
    baseline_cases = case_outcomes(reports["original"])
    critical_regressions = _critical_regressions(reports["original"], reports["planned"])
    rows: list[dict[str, object]] = []
    for backend in MEASURED_BACKENDS:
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
                "retrieval_targets": _retrieval_targets(reports[backend]),
                "stages_observed": _stages_observed(reports[backend]),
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
        "retrieval_targets": {row["backend"]: row["retrieval_targets"] for row in rows},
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
    index: LocalCorpusIndex,
) -> tuple[dict[str, object], dict[str, float]]:
    """Run original-only and planned on one dataset; return comparison + timings."""
    cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite in RETRIEVAL_SUITES]
    reports: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    for backend in MEASURED_BACKENDS:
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
        )
        write_report(report, output / backend)
        reports[backend] = report
    comparison = _compare_dataset(
        reports,
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        require_hard_gates=requested_suite == "retrieval",
    )
    comparison["warm_latency"] = await _measure_warm_latency(cases, settings=settings, index=index)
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
    locked criteria pass on BOTH datasets. The comparison also carries a
    ``latency`` block: measured warm per-query medians/p95s, planned variant
    and ranking-call counts, the declared budget, and budget findings
    (evidence, never a veto).
    """
    settings = Settings()
    records, index = load_corpus_index(settings.data_dir, settings.docs_dir)
    del records
    development_bytes = dataset_path.read_bytes()
    development, development_timings = await _measure_dataset(
        dataset_path=dataset_path,
        dataset_bytes=development_bytes,
        settings=settings,
        output=output / "development",
        requested_suite="retrieval",
        index=index,
    )
    holdout_bytes = holdout_dataset_path.read_bytes()
    holdout, holdout_timings = await _measure_dataset(
        dataset_path=holdout_dataset_path,
        dataset_bytes=holdout_bytes,
        settings=settings,
        output=output / "holdout",
        requested_suite="retrieval_holdout",
        index=index,
    )
    promote_planned = (
        development["decision"] == "promote_planned" and holdout["decision"] == "promote_planned"
    )
    comparison: dict[str, object] = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "baseline": "original",
        "decision": "promote_planned" if promote_planned else "retain_original",
        "winner": "planned" if promote_planned else "original",
        "profiles": _profile_rows(),
        "datasets": {
            "development": development,
            "holdout": holdout,
        },
        "latency": _latency_block(
            {
                "development": _typed_warm_latency(development.get("warm_latency")),
                "holdout": _typed_warm_latency(holdout.get("warm_latency")),
            },
            warm_repetitions=WARM_REPETITIONS,
        ),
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
        "warm_latency_ms_per_query": {
            dataset: {
                backend: {
                    "median": _latency_metric(_typed_latency_stats(stats, backend), "median_ms"),
                    "p95": _latency_metric(_typed_latency_stats(stats, backend), "p95_ms"),
                }
                for backend in MEASURED_BACKENDS
            }
            for dataset, stats in (
                ("development", _typed_warm_latency(development.get("warm_latency"))),
                ("holdout", _typed_warm_latency(holdout.get("warm_latency"))),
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


def _render_dataset_markdown(lines: list[str], label: str, dataset: object) -> None:
    """Render one dataset's comparison section with retrieval-target language."""
    if not isinstance(dataset, dict):
        return
    rows = _backend_rows(dataset)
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
    # Retrieval-target coverage (never "holdout hard gates failed"): critical
    # retrieval cases place their reviewed evidence inside the required
    # top-k or they are reported as targets missed.
    targets = dataset.get("retrieval_targets")
    if isinstance(targets, dict):
        original_targets = targets.get("original")
        planned_targets = targets.get("planned")
        if isinstance(original_targets, dict) and isinstance(planned_targets, dict):
            lines.append(
                f"- Retrieval target coverage (critical cases inside required "
                f"top-k): original {original_targets.get('covered')}/"
                f"{original_targets.get('total')}, planned "
                f"{planned_targets.get('covered')}/{planned_targets.get('total')}"
            )
    lines.append("")
    lines.append(
        "| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | "
        "critical misses | regressions |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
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


def _render_latency_markdown(lines: list[str], latency: object) -> None:
    """Render the measured warm-latency evidence section."""
    if not isinstance(latency, dict):
        return
    lines.append("## Warm latency evidence (measured)")
    lines.append("")
    lines.append(
        f"- Declared budget: {latency.get('budget_ms_per_query')} ms/query absolute, "
        f"{latency.get('budget_factor_vs_original')}x original factor"
    )
    lines.append(f"- Planner fingerprint: {latency.get('planner_fingerprint')}")
    lines.append(f"- Warm repetitions per query: {latency.get('warm_repetitions')}")
    lines.append(f"- Machine: {latency.get('machine')}")
    latency_datasets = latency.get("datasets")
    if isinstance(latency_datasets, dict):
        for label in ("development", "holdout"):
            stats = latency_datasets.get(label)
            if not isinstance(stats, dict):
                continue
            lines.append("")
            lines.append(f"### {label} (per query)")
            for backend in MEASURED_BACKENDS:
                backend_stats = stats.get(backend)
                if not isinstance(backend_stats, dict):
                    continue
                median = backend_stats.get("median_ms")
                p95 = backend_stats.get("p95_ms")
                extra = ""
                if backend == "planned":
                    variants = backend_stats.get("variants_per_query")
                    ranking_calls = backend_stats.get("ranking_calls_per_query")
                    if isinstance(variants, dict) and isinstance(ranking_calls, dict):
                        extra = (
                            f"; variants/query median {variants.get('median')}, "
                            f"p95 {variants.get('p95')}; ranking calls/query median "
                            f"{ranking_calls.get('median')}, p95 {ranking_calls.get('p95')}"
                        )
                lines.append(f"- {backend}: median {median} ms, p95 {p95} ms{extra}")
            lines.append(f"- Budget exceeded: {stats.get('budget_exceeded')}")
    findings = latency.get("findings")
    if isinstance(findings, list) and findings:
        lines.append("")
        lines.append("Findings:")
        for finding in findings:
            lines.append(f"- {finding}")
    lines.append("")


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
            _render_dataset_markdown(lines, label, datasets.get(label))
    _render_latency_markdown(lines, comparison.get("latency"))
    (output / "report.md").write_text("\n".join(lines) + "\n")
