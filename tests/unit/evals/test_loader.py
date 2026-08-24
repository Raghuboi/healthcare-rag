"""Dataset catalog loader: fingerprints, stable order, duplicates, consistency.

These tests run against the real checkout datasets (the loader's job is to
police exactly those files) plus synthetic tmp catalogs for the failure
modes. The blindness invariants asserted here are the mechanical record of
the F013 holdout fix: behavior-holdout and retrieval-holdout-v2 rows must
never duplicate any development query text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from evals.loader import (
    blind_holdout_leaks,
)

_EVALS_ROOT = Path(__file__).resolve().parents[3] / "evals"


def _write_dataset(path: Path, name: str, cases: list[dict[str, object]]) -> None:
    """Write a minimal valid dataset document for synthetic catalogs."""
    import yaml

    if name == "behavior-holdout.yaml":
        document = {
            "schema_version": 1,
            "dataset": "behavior-holdout",
            "route_version": "route-bank-v1",
            "strategy": "exemplar",
            "model": {
                "model_id": "local-vocabulary-encoder-v1",
                "model_revision": "43219020c534f35dea94e89b954d6c73b5dcf852191cf817481779821673aef2",
            },
            "class_thresholds": {"urgent_event": 0.35},
            "winner_margin": 0.015,
            "examples": [
                {
                    "id": str(case["id"]),
                    "query": str(case["query"]),
                    "intent": "urgent_event",
                    "role": "measure",
                    "hash": hashlib.sha256(str(case["query"]).encode("utf-8")).hexdigest(),
                }
                for case in cases
            ],
        }
    else:
        document = {
            "schema_version": 4,
            "evaluator_version": 4,
            "review": {"method": "synthetic", "reviewed_at": "2026-08-23"},
            "supported_products": ["lipitor"],
            "corpus_revision": {"lipitor": "7442c42def042762"},
            "cases": cases,
        }
    (path / name).write_text(yaml.safe_dump(document), encoding="utf-8")





def test_behavior_holdout_and_v2_have_zero_blind_leaks() -> None:
    assert blind_holdout_leaks(_EVALS_ROOT) == ()
