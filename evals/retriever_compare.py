"""Offline lexical/dense/RRF comparison over one frozen corpus and case set."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from evals.execution import load_corpus_index, run_suite
from evals.models import Suite, load_cases_bytes
from evals.reports import build_report, write_report
from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever
from healthcare_rag.adapters.retrieval.local_dense import (
    LocalDenseRetriever,
    LocalHybridRetriever,
    SentenceTransformerEmbedder,
    load_dense_index,
)
from healthcare_rag.application.ports import Retriever
from healthcare_rag.retrieval.dense import RetrievalConfig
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


def _retrieval_metrics(report: dict[str, object]) -> dict[str, float]:
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("retrieval"), dict):
        raise ValueError("backend report missing retrieval metrics")
    retrieval = metrics["retrieval"]
    result: dict[str, float] = {}
    for key in _METRIC_KEYS:
        value = retrieval.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"backend report missing metric {key}")
        result[key] = float(value)
    return result


def _case_outcomes(report: dict[str, object]) -> dict[str, bool]:
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("backend report missing cases")
    outcomes: dict[str, bool] = {}
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError("backend report contains malformed case")
        case_id = item.get("id")
        passed = item.get("passed")
        if not isinstance(case_id, str) or not isinstance(passed, bool):
            raise ValueError("backend report case outcome malformed")
        outcomes[case_id] = passed
    return outcomes


async def run_retriever_comparison(
    *,
    backends: Sequence[str],
    output: Path,
    config: RetrievalConfig,
    index_dir: Path,
    dataset_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run independent backends and write canonical reports plus volatile timings."""
    requested = tuple(backends)
    if requested != ("bm25", "dense", "rrf"):
        raise ValueError("backends must be exactly bm25,dense,rrf in independent order")
    settings = Settings()
    dataset_bytes = dataset_path.read_bytes()
    cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite is Suite.RETRIEVAL]
    _records, lexical_index = load_corpus_index(settings.data_dir, settings.docs_dir)
    dense_index = load_dense_index(lexical_index, config, index_dir)
    embedder = SentenceTransformerEmbedder(config)
    dense = LocalDenseRetriever(
        dense_index,
        embedder,
        limit=config.candidate_depth,
    )
    lexical = LocalBM25Retriever(lexical_index, limit=config.candidate_depth)
    hybrid = LocalHybridRetriever(
        lexical,
        dense,
        dense_index,
        config,
        limit=config.candidate_depth,
    )
    retrievers: dict[str, Retriever] = {"bm25": lexical, "dense": dense, "rrf": hybrid}
    reports: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    for backend in requested:
        started = time.perf_counter()
        results, context = await run_suite(
            cases,
            settings=settings,
            backend=backend,
            rank_limit=config.candidate_depth,
            retriever_override=retrievers[backend] if backend != "bm25" else None,
            index_fingerprint_override=(
                dense_index.metadata.index_fingerprint if backend != "bm25" else None
            ),
        )
        timings[backend] = (time.perf_counter() - started) * 1000 / max(len(cases), 1)
        report = build_report(
            results,
            requested_suite="retrieval",
            dataset_path=dataset_path,
            dataset_bytes=dataset_bytes,
            backend=backend,
            profile="retriever-comparison",
            corpus_fingerprint=context.corpus_fingerprint,
            index_fingerprint=context.index_fingerprint,
            prompt_fingerprint=context.prompt_fingerprint,
            evaluator_fingerprint=context.evaluator_fingerprint,
            source_tree_fingerprint=context.source_tree_fingerprint,
            active_revisions=context.active_revisions,
        )
        write_report(report, output / backend)
        reports[backend] = report

    baseline_metrics = _retrieval_metrics(reports["bm25"])
    rows: list[dict[str, object]] = []
    baseline_cases = _case_outcomes(reports["bm25"])
    for backend in requested:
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
                "deltas_vs_bm25": {
                    key: metrics[key] - baseline_metrics[key] for key in _METRIC_KEYS
                },
                "regressed_case_ids": regressions,
            }
        )
    rrf_row = next(row for row in rows if row["backend"] == "rrf")
    promote_rrf = rrf_row["non_inferior"] is True
    comparison = {
        "schema_version": 1,
        "config_fingerprint": config.fingerprint,
        "dense_index_fingerprint": dense_index.metadata.index_fingerprint,
        "baseline": "bm25",
        "decision": "promote_rrf" if promote_rrf else "retain_bm25",
        "winner": "rrf" if promote_rrf else "bm25",
        "criteria": {
            "hard_gates": "pass",
            "hit_at_5": ">= bm25",
            "reciprocal_rank": ">= bm25",
            "ndcg_at_5": ">= bm25",
            "missing_critical_evidence": "<= bm25",
            "duplicate_evidence_rate": "<= bm25",
            "regressed_case_ids": "empty",
        },
        "backends": rows,
    }
    runtime = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": timings,
        "latency_budget_ms": config.latency_budget_ms,
        "rrf_within_budget": timings["rrf"] <= config.latency_budget_ms,
        "dense_artifact_bytes": sum(
            path.stat().st_size for path in index_dir.iterdir() if path.is_file()
        ),
    }
    return comparison, runtime


def write_retriever_comparison(
    comparison: dict[str, object], runtime: dict[str, object], output: Path
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (output / "runtime-metadata.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# Retriever comparison",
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
