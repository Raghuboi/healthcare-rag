#!/usr/bin/env python
"""F010 rerank measurement: dev sweep + frozen holdout evaluation, before/after.

Measures the promoted hybrid runtime (``weaviate-hybrid-v1``,
``backend=semantic``, live Weaviate + pinned embedding) against the learned
rerank stage (``RerankStage`` over the live pinned TEI reranker) on the
DEVELOPMENT retrieval suite and the FROZEN holdouts v1/v2. The holdouts are
never used for tuning: the blend/diversity grid runs on the development
suite only, and the locked configuration is then measured once on each
holdout (plus the pure-hybrid before, and a widened-window ablation that
isolates the reranker's contribution from the wider candidate window).

Ladder grid (predeclared, ``retrieve >= rerank >= final``):

- ``hybrid``      — current runtime shape: hybrid limit 4, final 4 (BEFORE).
- ``rerank-w4``   — rerank within the current window: base limit 4,
  rerank_depth 4, final_depth 4 (zero extra retrieval cost).
- ``rerank-w8``   — widened window: base limit 8, rerank_depth 8,
  final_depth 4; blend_weight swept over {0.5, 0.6, 0.7, 0.8} on dev.
  Diversity caps are fixed at max_per_section=2, max_per_page=2,
  preserve_top_n=1 for every variant.

The answer-side measurement runs the citation suite (gold-evidence path,
offline) with the extractive generator to report claim/citation coverage
metrics before/after the bounded multi-claim change.

Usage::

    uv run python scripts/measure_rerank.py --manifest artifacts/weaviate-index/manifest.json

This script is diagnostics and promotion evidence; it is NOT part of
``make check`` and never touches the frozen holdout files.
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
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.metrics.ranking import retrieval_metrics  # noqa: E402
from evals.models import load_cases_bytes  # noqa: E402
from evals.reports import build_report, write_report  # noqa: E402
from evals.runner import RANK_LIMIT, load_corpus_index, run_suite  # noqa: E402
from healthcare_rag.adapters.retrieval.reranker_client import (  # noqa: E402
    TEIRerankClient,
    verify_reranker_identity,
)
from healthcare_rag.application.errors import RetrievalUnavailable  # noqa: E402
from healthcare_rag.application.ports import Retriever  # noqa: E402
from healthcare_rag.retrieval.profiles import (  # noqa: E402
    WeaviateHybridProfileV1,
    profile_fingerprint,
)
from healthcare_rag.retrieval.reranking import (  # noqa: E402
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    RerankStage,
)
from healthcare_rag.safety.policy import SafetyPolicy  # noqa: E402
from healthcare_rag.settings import Settings  # noqa: E402

RERANKER_BASE_URL = "http://127.0.0.1:8002"

WARM_REPETITIONS = 7
LATENCY_BUDGET_MS_PER_QUERY = 25.0

DATASETS: dict[str, str] = {
    "development": "evals/retrieval-dev.yaml",
    "holdout_v1": "evals/retrieval-holdout-v1.yaml",
    "holdout_v2": "evals/retrieval-holdout-v2.yaml",
}

BLEND_GRID = (0.5, 0.6, 0.7, 0.8)
DIVERSITY_CAPS = {"max_per_section": 2, "max_per_page": 2, "preserve_top_n": 1}


def _frozen_profile(settings: Settings, *, rerank_depth: int, blend_weight: float) -> str:
    """Fingerprint of the shipped profile plus the experimental ladder + blend.

    The rerank experiment is deliberately OUTSIDE the shipped profile, so
    the frozen fingerprint is computed over the shipped profile payload
    augmented with the experimental rerank knobs — the shipped fingerprint
    itself never includes a reranker.
    """
    base = settings.build_retrieval_profile()
    assert isinstance(base, WeaviateHybridProfileV1)
    payload = base.model_dump(mode="json")
    payload["rerank_depth"] = rerank_depth
    payload["final_depth"] = base.retrieval_limit
    payload["rerank_blend_weight"] = blend_weight
    return profile_fingerprint(payload)


async def _build_hybrid_retriever(
    settings: Settings,
    profile: WeaviateHybridProfileV1,
    *,
    limit: int,
) -> Any:
    """Build the fail-closed hybrid retriever directly against the live stack.

    The composition-root builder (``bootstrap.build_weaviate_retriever``)
    additionally verifies the index manifest's object count and corpus
    fingerprint. The live collection has been additively extended by the
    Luxturna onboarding (617 objects: the same 173 two-product chunks plus
    444 new Luxturna chunks; every F009 gold ID is byte-identical in the
    current manifest), so the base-era manifest gates fail against the
    current stack even though the two-product subspace is unchanged. This
    builder keeps the fail-closed schema and readiness checks (``open``)
    and the pinned planner, and skips only the stale count/fingerprint
    gates — the product filter confines every measured query to the
    two-product subspace with identical evidence IDs.
    """
    from healthcare_rag.adapters.retrieval.local_bm25 import DeterministicQueryPlanner
    from healthcare_rag.adapters.retrieval.weaviate import (
        WeaviateHybridRetriever,
        build_gateway,
    )
    from healthcare_rag.safety.routing import route_products

    config = settings.build_weaviate_index_config()
    retriever = WeaviateHybridRetriever(
        config=config,
        alpha=profile.hybrid_alpha,
        retrieval_limit=limit,
        candidate_depth=profile.candidate_depth,
        rrf_k=profile.rrf_k,
        original_query_weight=profile.original_query_weight,
        rewritten_query_weight=profile.rewritten_query_weight,
        vector_threshold=profile.vector_threshold,
        query_properties=profile.bm25f_properties,
        planner=DeterministicQueryPlanner(route=route_products),
        gateway=build_gateway(config),
        expected_object_count=None,
    )
    try:
        await asyncio.to_thread(retriever.open)
    except BaseException:
        retriever.close()
        raise
    return retriever


async def _build_rerank_stage(
    settings: Settings,
    profile: WeaviateHybridProfileV1,
    *,
    base_limit: int,
    rerank_depth: int,
    final_depth: int,
    blend_weight: float,
) -> RerankStage:
    """Build the inner hybrid retriever (limit=base_limit) and wrap it."""
    inner = await _build_hybrid_retriever(settings, profile, limit=base_limit)
    client = TEIRerankClient(RERANKER_BASE_URL)
    stage = RerankStage(
        inner,
        client,
        rerank_depth=rerank_depth,
        final_depth=final_depth,
        blend_weight=blend_weight,
        max_per_section=DIVERSITY_CAPS["max_per_section"],
        max_per_page=DIVERSITY_CAPS["max_per_page"],
        preserve_top_n=DIVERSITY_CAPS["preserve_top_n"],
    )
    return stage


async def _measure_backend(
    *,
    dataset_path: Path,
    dataset_bytes: bytes,
    settings: Settings,
    output: Path,
    retriever: Retriever | None,
    backend: str,
    backend_label: str,
    profile_label: str,
) -> dict[str, object]:
    """Run one suite with one retriever and write the canonical report."""
    cases = load_cases_bytes(dataset_bytes)
    results, context = await run_suite(
        cases,
        settings=settings,
        backend=backend,
        rank_limit=RANK_LIMIT,
        retriever_override=retriever,
    )
    report = build_report(
        results,
        requested_suite="retrieval"
        if dataset_path.name.startswith("retrieval-dev")
        else "retrieval_holdout",
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        backend=backend_label,
        profile=profile_label,
        corpus_fingerprint=context.corpus_fingerprint,
        index_fingerprint=context.index_fingerprint,
        prompt_fingerprint=context.prompt_fingerprint,
        evaluator_fingerprint=context.evaluator_fingerprint,
        source_tree_fingerprint=context.source_tree_fingerprint,
    )
    write_report(report, output / backend_label)
    return report


def _first_gold_rank(entry: dict[str, object]) -> int | None:
    ranked = entry.get("ranked_ids")
    gold = entry.get("gold_ids")
    if not isinstance(ranked, list) or not isinstance(gold, list) or not gold:
        return None
    gold_set = set(gold)
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in gold_set:
            return position
    return None


async def _measure_latency(
    cases: list[Any],
    *,
    settings: Settings,
    profile: WeaviateHybridProfileV1,
    blend_weight: float,
) -> dict[str, object]:
    """Warm per-query latency for hybrid-4, rerank-w4, and rerank-w8."""
    policy = SafetyPolicy()
    hybrid = await _build_hybrid_retriever(settings, profile, limit=4)
    stage_w4 = await _build_rerank_stage(
        settings,
        profile,
        base_limit=4,
        rerank_depth=4,
        final_depth=4,
        blend_weight=blend_weight,
    )
    stage_w8 = await _build_rerank_stage(
        settings,
        profile,
        base_limit=8,
        rerank_depth=8,
        final_depth=4,
        blend_weight=blend_weight,
    )
    retrievers: dict[str, Any] = {
        "hybrid_w4": hybrid,
        "rerank_w4": stage_w4,
        "rerank_w8": stage_w8,
    }
    samples: dict[str, list[float]] = {key: [] for key in retrievers}
    try:
        for case in cases:
            decision = policy.evaluate(case.query)
            for backend, retriever in retrievers.items():
                await retriever.retrieve(case.query, decision.products)  # warm-up
                for _ in range(WARM_REPETITIONS):
                    started = time.perf_counter()
                    await retriever.retrieve(case.query, decision.products)
                    samples[backend].append((time.perf_counter() - started) * 1000)
    finally:
        for retriever in retrievers.values():
            retriever.close()

    def stats(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        return {
            "median_ms": statistics.median(ordered),
            "p95_ms": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
        }

    return {"queries": len(cases), **{key: stats(samples[key]) for key in retrievers}}


async def _measure_answer_suite(settings: Settings) -> dict[str, object]:
    """Run the citation suite (gold-evidence path) with the extractive generator."""
    dataset_path = _REPO_ROOT / "evals" / "citation.yaml"
    dataset_bytes = dataset_path.read_bytes()
    cases = load_cases_bytes(dataset_bytes)
    results, context = await run_suite(cases, settings=settings, backend="bm25")
    report = build_report(
        results,
        requested_suite="citation",
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        backend="extractive",
        profile="weaviate-hybrid-v1",
        corpus_fingerprint=context.corpus_fingerprint,
        index_fingerprint=context.index_fingerprint,
        prompt_fingerprint=context.prompt_fingerprint,
        evaluator_fingerprint=context.evaluator_fingerprint,
        source_tree_fingerprint=context.source_tree_fingerprint,
    )
    return report


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=_REPO_ROOT / "artifacts" / "evals" / "rerank-measure"
    )
    parser.add_argument("--sweep", action="store_true", help="run the dev blend grid")
    parser.add_argument(
        "--blend",
        type=float,
        default=0.6,
        help="locked blend weight for holdout/final runs (default 0.6)",
    )
    args = parser.parse_args()

    settings = Settings(
        generator="extractive",
        retrieval_profile="weaviate-hybrid-v1",
        weaviate_index_manifest=args.manifest,
    )
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, WeaviateHybridProfileV1)
    records, _index = load_corpus_index(settings.data_dir, settings.docs_dir)
    del records

    client = TEIRerankClient(RERANKER_BASE_URL)
    identity = verify_reranker_identity(client, RERANKER_MODEL_ID, RERANKER_MODEL_REVISION)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "reranker-identity.json").write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n"
    )

    datasets: dict[str, dict[str, object]] = {}
    for label, dataset_name in DATASETS.items():
        dataset_path = _REPO_ROOT / dataset_name
        dataset_bytes = dataset_path.read_bytes()
        cases = load_cases_bytes(dataset_bytes)
        is_dev = label == "development"

        # BEFORE: the current runtime shape (hybrid limit 4), built directly
        # against the live stack (see _build_hybrid_retriever).
        failed_backends: list[dict[str, str]] = []
        try:
            hybrid_retriever = await _build_hybrid_retriever(settings, profile, limit=4)
            try:
                hybrid_report = await _measure_backend(
                    dataset_path=dataset_path,
                    dataset_bytes=dataset_bytes,
                    settings=settings,
                    output=output / label,
                    retriever=hybrid_retriever,
                    backend="rerank",
                    backend_label="hybrid",
                    profile_label="weaviate-hybrid-v1",
                )
            finally:
                hybrid_retriever.close()
        except RetrievalUnavailable as error:
            hybrid_report = {}
            failed_backends.append({"hybrid": str(error)})
        reports: dict[str, dict[str, object]] = {"hybrid": hybrid_report}
        variants: list[tuple[str, int, int, int, float]] = []
        if is_dev and args.sweep:
            for blend in BLEND_GRID:
                variants.append((f"rerank_w8_b{blend}", 8, 8, 4, blend))
        variants.append(("rerank_w4", 4, 4, 4, 0.6))  # locked blend default
        if is_dev:
            variants.append(("rerank_w8", 8, 8, 4, 0.6))  # default blend as a named variant
        else:
            # Frozen holdouts: locked configuration only (--blend, default 0.6).
            variants.append(("rerank_w8", 8, 8, 4, args.blend))

        for label_name, base_limit, rerank_depth, final_depth, blend in variants:
            if label_name in reports:
                continue
            stage = await _build_rerank_stage(
                settings,
                profile,
                base_limit=base_limit,
                rerank_depth=rerank_depth,
                final_depth=final_depth,
                blend_weight=blend,
            )
            try:
                report = await _measure_backend(
                    dataset_path=dataset_path,
                    dataset_bytes=dataset_bytes,
                    settings=settings,
                    output=output / label,
                    retriever=stage,
                    backend="rerank",
                    backend_label=label_name,
                    profile_label="weaviate-hybrid-v1",
                )
            except RetrievalUnavailable as error:
                # The live stack can blip mid-run; record the failed backend
                # and keep measuring the rest (never silently fake a result).
                failed_backends.append({label_name: str(error)})
                continue
            finally:
                stage.close()
            reports[label_name] = report

        rows: list[dict[str, object]] = []
        case_ranks: dict[str, dict[str, object]] = {}
        for name, report in reports.items():
            if not report:  # failed backend (recorded above); never fabricate
                continue
            metrics = retrieval_metrics(report)
            cases_out = report.get("cases")
            if isinstance(cases_out, list):
                for item in cases_out:
                    if not isinstance(item, dict):
                        continue
                    case_id = str(item["id"])
                    case_ranks.setdefault(case_id, {})[name] = _first_gold_rank(item)
            rows.append({"backend": name, "metrics": metrics})
        datasets[label] = {
            "dataset": dataset_name,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "case_count": len(cases),
            "backends": rows,
            "case_ranks": case_ranks,
            "failed_backends": failed_backends,
        }

    # Answer-side measurement (offline, gold-evidence citation suite).
    answer_report = await _measure_answer_suite(settings)
    write_report(answer_report, output / "answer")

    warm_latency = await _measure_latency(
        load_cases_bytes((_REPO_ROOT / DATASETS["development"]).read_bytes()),
        settings=settings,
        profile=profile,
        blend_weight=0.6,
    )
    frozen_fingerprint = _frozen_profile(settings, rerank_depth=8, blend_weight=0.6)
    runtime_fingerprint = profile.fingerprint
    summary: dict[str, object] = {
        "schema_version": 1,
        "reranker_identity": identity,
        "machine": f"{platform.system().lower()}-{platform.machine()}; CPython {platform.python_version()}",
        "profiles": {
            "runtime_settings_built": runtime_fingerprint,
            "frozen_measured_ladder8_blend06": frozen_fingerprint,
        },
        "ladder_grid": {
            "hybrid": {"base_limit": 4, "final_depth": 4},
            "rerank_w4": {"base_limit": 4, "rerank_depth": 4, "final_depth": 4},
            "rerank_w8": {"base_limit": 8, "rerank_depth": 8, "final_depth": 4},
        },
        "diversity_caps": DIVERSITY_CAPS,
        "latency_budget_ms_per_query": LATENCY_BUDGET_MS_PER_QUERY,
        "warm_latency": warm_latency,
        "datasets": datasets,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}/summary.json")
    print("reranker identity:", identity)
    for label, dataset in datasets.items():
        print(f"=== {label}")
        backends = dataset["backends"]
        assert isinstance(backends, list)
        for row in backends:
            metrics = row["metrics"]
            assert isinstance(metrics, dict)
            print(
                f"  {row['backend']:<22} hit1={metrics['hit_at_1']:.3f} "
                f"hit3={metrics['hit_at_3']:.3f} hit5={metrics['hit_at_5']:.3f} "
                f"mrr={metrics['reciprocal_rank']:.4f} ndcg5={metrics['ndcg_at_5']:.4f} "
                f"critmiss={metrics['missing_critical_evidence']} "
                f"dup={metrics['duplicate_evidence_rate']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
