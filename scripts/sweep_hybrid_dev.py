#!/usr/bin/env python
"""Dev-only tuning sweep for the hybrid profile (F009 step 4).

Runs the lexical-vs-hybrid comparison on the DEVELOPMENT retrieval suite
only for a bounded grid of alpha / rrf_k / variant_weight / threshold /
candidate_depth values, and prints a compact table of aggregate metrics per
configuration. Holdout datasets are never touched here; the final locked
configuration is then measured on the holdouts by
scripts/compare_hybrid_vs_lexical.py (without sweep flags).

Usage: uv run python scripts/sweep_hybrid_dev.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from compare_hybrid_vs_lexical import run_comparison  # noqa: E402

from healthcare_rag.settings import Settings  # noqa: E402

DEV_DATASET = _REPO_ROOT / "evals" / "retrieval-dev.yaml"
MANIFEST = _REPO_ROOT / "artifacts" / "weaviate-index" / "manifest.json"
OUTPUT_ROOT = _REPO_ROOT / "artifacts" / "evals" / "hybrid-sweep"

GRID: list[dict[str, Any]] = [
    {"hybrid_alpha": 0.3},
    {"hybrid_alpha": 0.5},
    {"hybrid_alpha": 0.7},
    {"hybrid_alpha": 0.9},
    {"hybrid_alpha": 0.5, "hybrid_rrf_k": 30},
    {"hybrid_alpha": 0.5, "hybrid_rrf_k": 90},
    {"hybrid_alpha": 0.5, "hybrid_variant_weight": 0.5},
    {"hybrid_alpha": 0.5, "hybrid_vector_threshold": 0.02},
    {"hybrid_alpha": 0.5, "hybrid_vector_threshold": 0.05},
    {"hybrid_alpha": 0.5, "hybrid_candidate_depth": 30},
]


async def main() -> int:
    output_root = OUTPUT_ROOT
    for index, overrides in enumerate(GRID):
        settings = Settings(
            generator="extractive",
            retrieval_profile="weaviate-hybrid-reranked-v1",
            weaviate_index_manifest=MANIFEST,
            **overrides,
        )
        label = "_".join(
            f"{key.replace('hybrid_', '')}-{value}" for key, value in overrides.items()
        )
        output = output_root / f"cfg-{index}-{label}"
        comparison, _runtime = await run_comparison(
            output=output,
            dataset_paths={"development": DEV_DATASET},
            settings=settings,
        )
        datasets = comparison["datasets"]
        if not isinstance(datasets, dict):
            raise ValueError("comparison report is missing datasets")
        dev = datasets["development"]
        if not isinstance(dev, dict):
            raise ValueError("development dataset block is missing")
        hybrid = next(row for row in dev["backends"] if row["backend"] == "hybrid")
        lexical = next(row for row in dev["backends"] if row["backend"] == "lexical")
        metrics = hybrid["metrics"]
        lexical_metrics = lexical["metrics"]
        print(
            f"cfg-{index:02d} {label:<52} "
            f"alpha={settings.hybrid_alpha} rrf={settings.hybrid_rrf_k} "
            f"w={settings.hybrid_variant_weight} th={settings.hybrid_vector_threshold} "
            f"d={settings.hybrid_candidate_depth} | "
            f"hit1={metrics['hit_at_1']:.3f}(lex {lexical_metrics['hit_at_1']:.3f}) "
            f"MRR={metrics['reciprocal_rank']:.3f}(lex {lexical_metrics['reciprocal_rank']:.3f}) "
            f"nDCG5={metrics['ndcg_at_5']:.3f}(lex {lexical_metrics['ndcg_at_5']:.3f}) "
            f"miss_crit={metrics['missing_critical_evidence']} "
            f"noninf={hybrid['non_inferior']} targets={hybrid['retrieval_targets']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
