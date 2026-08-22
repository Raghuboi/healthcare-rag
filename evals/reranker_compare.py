"""Incremental RRF-to-CrossEncoder reranking evaluation."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from evals.execution import load_corpus_index, run_suite
from evals.models import Suite, load_cases_bytes
from evals.reports import build_report, write_report
from healthcare_rag.adapters.reranking.cross_encoder import (
    CrossEncoderReranker,
    RerankingRetriever,
)
from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever
from healthcare_rag.adapters.retrieval.local_dense import (
    LocalDenseRetriever,
    LocalHybridRetriever,
    SentenceTransformerEmbedder,
    load_dense_index,
)
from healthcare_rag.retrieval.dense import load_retrieval_config
from healthcare_rag.retrieval.reranking import load_reranker_config
from healthcare_rag.settings import Settings


def _metrics(report: dict[str, object]) -> dict[str, float]:
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("retrieval"), dict):
        raise ValueError("reranker report missing retrieval metrics")
    retrieval = metrics["retrieval"]
    keys = ("hit_at_1", "hit_at_5", "reciprocal_rank", "ndcg_at_5", "missing_critical_evidence")
    result: dict[str, float] = {}
    for key in keys:
        value = retrieval.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"reranker report missing {key}")
        result[key] = float(value)
    return result


def _cases(report: dict[str, object]) -> dict[str, dict[str, object]]:
    rows = report.get("cases")
    if not isinstance(rows, list):
        raise ValueError("reranker report missing cases")
    result: dict[str, dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("reranker report case malformed")
        result[row["id"]] = row
    return result


async def run_reranker_comparison(
    *,
    output: Path,
    dense_index_dir: Path,
    retrieval_config_path: Path,
    reranker_config_path: Path,
    dataset_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    settings = Settings()
    dataset_bytes = dataset_path.read_bytes()
    eval_cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite is Suite.RETRIEVAL]
    _records, lexical_index = load_corpus_index(settings.data_dir, settings.docs_dir)
    retrieval_config = load_retrieval_config(retrieval_config_path)
    dense_index = load_dense_index(lexical_index, retrieval_config, dense_index_dir)
    embedder = SentenceTransformerEmbedder(retrieval_config)
    dense = LocalDenseRetriever(dense_index, embedder, limit=retrieval_config.candidate_depth)
    lexical = LocalBM25Retriever(lexical_index, limit=retrieval_config.candidate_depth)
    rrf = LocalHybridRetriever(
        lexical,
        dense,
        dense_index,
        retrieval_config,
        limit=retrieval_config.candidate_depth,
    )
    reranker_config = load_reranker_config(reranker_config_path)
    cross_encoder = CrossEncoderReranker(reranker_config)
    reranked = RerankingRetriever(
        rrf,
        cross_encoder,
        reranker_config,
        output_limit=retrieval_config.candidate_depth,
    )
    reports: dict[str, dict[str, object]] = {}
    for backend, retriever in (("rrf", rrf), ("rerank", reranked)):
        results, context = await run_suite(
            eval_cases,
            settings=settings,
            backend=backend,
            rank_limit=retrieval_config.candidate_depth,
            retriever_override=retriever,
            index_fingerprint_override=dense_index.metadata.index_fingerprint,
        )
        report = build_report(
            results,
            requested_suite="retrieval",
            dataset_path=dataset_path,
            dataset_bytes=dataset_bytes,
            backend=backend,
            profile="reranker-comparison",
            corpus_fingerprint=context.corpus_fingerprint,
            index_fingerprint=context.index_fingerprint,
            prompt_fingerprint=context.prompt_fingerprint,
            evaluator_fingerprint=context.evaluator_fingerprint,
            source_tree_fingerprint=context.source_tree_fingerprint,
            active_revisions=context.active_revisions,
        )
        write_report(report, output / backend)
        reports[backend] = report

    baseline_metrics = _metrics(reports["rrf"])
    candidate_metrics = _metrics(reports["rerank"])
    baseline_cases = _cases(reports["rrf"])
    candidate_cases = _cases(reports["rerank"])
    improved: list[str] = []
    harmed: list[str] = []
    hard_baseline_pass_regressions: list[str] = []
    top1_baseline = 0
    top1_preserved = 0
    hard_baseline_rr: list[float] = []
    hard_candidate_rr: list[float] = []
    for case_id in sorted(baseline_cases):
        baseline = baseline_cases[case_id]
        candidate = candidate_cases[case_id]
        baseline_retrieval = baseline.get("retrieval_metrics")
        candidate_retrieval = candidate.get("retrieval_metrics")
        if not isinstance(baseline_retrieval, dict) or not isinstance(candidate_retrieval, dict):
            raise ValueError("reranker case metrics malformed")
        baseline_rr = float(baseline_retrieval["reciprocal_rank"])
        candidate_rr = float(candidate_retrieval["reciprocal_rank"])
        if candidate_rr > baseline_rr:
            improved.append(case_id)
        elif candidate_rr < baseline_rr:
            harmed.append(case_id)
        if baseline.get("passed") is True and candidate.get("passed") is not True:
            hard_baseline_pass_regressions.append(case_id)
        if baseline_retrieval.get("hit_at_1") == 1.0:
            top1_baseline += 1
            if candidate_retrieval.get("hit_at_1") == 1.0:
                top1_preserved += 1
        if baseline.get("difficulty") == "hard":
            hard_baseline_rr.append(baseline_rr)
            hard_candidate_rr.append(candidate_rr)
    top1_preservation = top1_preserved / top1_baseline if top1_baseline else 1.0
    hard_query_lift = (
        statistics.fmean(hard_candidate_rr) - statistics.fmean(hard_baseline_rr)
        if hard_baseline_rr
        else 0.0
    )
    candidate_hard = reports["rerank"].get("hard_gates")
    if not isinstance(candidate_hard, dict):
        raise ValueError("reranker report missing hard gates")
    mean_inference = (
        statistics.fmean(cross_encoder.inference_milliseconds)
        if cross_encoder.inference_milliseconds
        else 0.0
    )
    within_latency = mean_inference <= reranker_config.latency_budget_ms
    promotable = (
        candidate_hard.get("passed") is True
        and not hard_baseline_pass_regressions
        and candidate_metrics["reciprocal_rank"] >= baseline_metrics["reciprocal_rank"]
        and candidate_metrics["ndcg_at_5"] >= baseline_metrics["ndcg_at_5"]
        and candidate_metrics["missing_critical_evidence"]
        <= baseline_metrics["missing_critical_evidence"]
        and top1_preservation == 1.0
        and within_latency
    )
    comparison = {
        "schema_version": 1,
        "baseline": "rrf",
        "candidate": reranker_config.id,
        "decision": "promote" if promotable else "reject",
        "promotable": promotable,
        "retrieval_config_fingerprint": retrieval_config.fingerprint,
        "reranker_config_fingerprint": reranker_config.fingerprint,
        "dense_index_fingerprint": dense_index.metadata.index_fingerprint,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "deltas": {key: candidate_metrics[key] - baseline_metrics[key] for key in baseline_metrics},
        "improved_case_ids": improved,
        "harmed_case_ids": harmed,
        "hard_baseline_pass_regressions": hard_baseline_pass_regressions,
        "top1_preservation": top1_preservation,
        "hard_query_mrr_lift": hard_query_lift,
        "candidate_truncation": {
            "retrieved": reranker_config.candidate_depth,
            "reranked": reranker_config.rerank_depth,
            "runtime_returned": reranker_config.final_depth,
            "evaluation_returned": retrieval_config.candidate_depth,
        },
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "cold_load_milliseconds": cross_encoder.load_milliseconds,
        "mean_warm_inference_milliseconds": mean_inference,
        "latency_budget_ms": reranker_config.latency_budget_ms,
        "within_latency_budget": within_latency,
        "model_memory_bytes": cross_encoder.model_memory_bytes,
        "model_artifact_bytes": cross_encoder.model_artifact_bytes,
    }
    return comparison, runtime


def write_reranker_comparison(
    comparison: dict[str, object], runtime: dict[str, object], output: Path
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (output / "runtime-metadata.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    improved = comparison.get("improved_case_ids")
    harmed = comparison.get("harmed_case_ids")
    regressions = comparison.get("hard_baseline_pass_regressions")
    lines = [
        "# Cross-encoder incremental lift",
        "",
        f"- Decision: {comparison['decision']}",
        f"- Promotable: {comparison['promotable']}",
        f"- Improved cases: {len(improved) if isinstance(improved, list) else '?'}",
        f"- Harmed cases: {len(harmed) if isinstance(harmed, list) else '?'}",
        f"- Baseline-pass regressions: {len(regressions) if isinstance(regressions, list) else '?'}",
        f"- Top-1 preservation: {comparison['top1_preservation']}",
        f"- Hard-query MRR lift: {comparison['hard_query_mrr_lift']}",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
