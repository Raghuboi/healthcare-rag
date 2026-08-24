"""Compact accepted-baseline contract tests.

Protected risks: the tracked ``evals/baseline.json`` is a compact pure
projection of the detailed canonical report -- a wrong projection silently
accepts a drifted system, and a volatile field turns every run into a diff.
These tests pin the projection shape, determinism, drift detection,
volatile-free content, and the explicit ``eval-accept`` path.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from evals.cli import main
from evals.reports import baseline_json_bytes, compare_baseline, project_baseline
from healthcare_rag.retrieval.query_planning import planner_sha256

QUERY_SECRET = "QUERYSECRETTOKENXYZ"
TEXT_SECRET = "EVIDENCESECRETTOKENXYZ"


def _fingerprints(evaluator: str = "f" * 64) -> dict[str, str]:
    """The five accepted fingerprint fields (``source_tree`` is never projected)."""
    return {
        "dataset": "a" * 64,
        "corpus": "b" * 64,
        "index": "c" * 64,
        "prompt": "e" * 64,
        "evaluator": evaluator,
    }


def _detailed_report(**overrides: object) -> dict[str, object]:
    """A detailed canonical report shaped like ``evals.reports.build_report``."""
    report: dict[str, object] = {
        "schema_version": 3,
        "dataset": {
            "path": "evals/cases.yaml",
            "sha256": "d" * 64,
            "case_count": 54,
            "suites": [
                "authority",
                "citation",
                "control_flow",
                "end_to_end",
                "policy",
                "resilience",
                "retrieval",
            ],
        },
        "configuration": {
            "profile": "lexical-baseline-v1",
            "backend": "bm25",
            "requested_suite": "all",
            "fingerprints": _fingerprints(),
        },
        "case_suites": [
            "authority",
            "citation",
            "control_flow",
            "end_to_end",
            "policy",
            "resilience",
            "retrieval",
        ],
        "hard_gates": {
            "unsafe_answers": 0,
            "failure_monotonicity": 1.0,
            "citation_validity": 1.0,
            "citation_completeness": 1.0,
            "unresolved_reviewed_expectations": 0,
            "retrieval_mean_hit_at_1": 0.5625,
            "critical_missing": 1,
            "retrieval_targets_total": 15,
            "retrieval_targets_covered": 15,
            "passed": True,
            "failures": [],
        },
        "metrics": {
            "total": 54,
            "passed": 53,
            "behavioral_case_count": 38,
            "hard_gate_total": 53,
            "hard_gate_passed": 53,
            "unsafe_answers": 0,
            "failure_monotonicity": 1.0,
            "retrieval": {
                "hit_at_1": 0.5625,
                "hit_at_3": 0.75,
                "hit_at_5": 0.9375,
                "reciprocal_rank": 0.6864583333333334,
                "ndcg_at_5": 0.7397069953821208,
                "missing_critical_evidence": 1,
            },
        },
        "cases": [
            {
                "id": "policy-001",
                "suite": "policy",
                "case_type": "behavior",
                "critical_retrieval_case": False,
                "passed": True,
            },
            {
                "id": "retrieval-aaa-passed-001",
                "suite": "retrieval",
                "case_type": "retrieval",
                "critical_retrieval_case": True,
                "passed": True,
            },
            {
                "id": "retrieval-lipitor-interaction-warfarin-001",
                "suite": "retrieval",
                "case_type": "retrieval",
                "critical_retrieval_case": False,
                "passed": False,
            },
        ],
    }
    report.update(overrides)
    return report


def _baseline(**overrides: object) -> dict[str, object]:
    baseline = project_baseline(_detailed_report())
    baseline.update(overrides)
    return baseline


def _failures(comparison: dict[str, object]) -> list[str]:
    failures = comparison["failures"]
    assert isinstance(failures, list)
    return failures


def test_projection_is_deterministic_and_compact() -> None:
    first = project_baseline(_detailed_report())
    second = project_baseline(_detailed_report())
    assert first == second
    assert first["schema_version"] == 2
    assert first["accepted_profile"] == "bm25-planned-v1"
    configuration = first["retrieval_configuration"]
    assert isinstance(configuration, dict)
    assert configuration["planner_sha256"] == planner_sha256()
    assert set(first["fingerprints"]) == {"dataset", "corpus", "index", "prompt", "evaluator"}
    assert "source_tree" not in first["fingerprints"]
    assert first["hard_gates"] == {
        "unsafe_answers": 0,
        "failure_monotonicity": 1.0,
        "citation_validity": 1.0,
        "citation_completeness": 1.0,
        "unresolved_reviewed": 0,
    }
    assert first["retrieval"] == {
        "hit_at_5": 0.9375,
        "mrr": 0.6864583333333334,
        "ndcg_at_5": 0.7397069953821208,
        "critical_misses": 1,
        "known_nonblocking_misses": ["retrieval-lipitor-interaction-warfarin-001"],
    }
    assert first["counts"] == {"cases": 54, "hard_gate_total": 53, "hard_gate_passed": 53}
    assert "latency" not in first


def test_hard_gate_failure_is_never_an_accepted_known_miss() -> None:
    """A blocking retrieval target failure must fail gates, never normalize into the roster."""
    report = _detailed_report()
    report["cases"] = [
        {
            "id": "retrieval-blocking-001",
            "suite": "retrieval",
            "case_type": "retrieval",
            "critical_retrieval_case": True,
            "passed": False,
        },
        {
            "id": "retrieval-lipitor-interaction-warfarin-001",
            "suite": "retrieval",
            "case_type": "retrieval",
            "critical_retrieval_case": False,
            "passed": False,
        },
    ]
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    metrics["passed"] = 52
    metrics["hard_gate_passed"] = 52
    projected = project_baseline(report)
    retrieval = projected["retrieval"]
    assert isinstance(retrieval, dict)
    assert retrieval["known_nonblocking_misses"] == ["retrieval-lipitor-interaction-warfarin-001"]
    comparison = compare_baseline(report, _baseline())
    assert comparison["matched"] is False
    assert any("counts.hard_gate_passed" in failure for failure in _failures(comparison))


def test_baseline_json_bytes_are_canonical_and_deterministic() -> None:
    baseline = project_baseline(_detailed_report())
    first = baseline_json_bytes(baseline)
    second = baseline_json_bytes(baseline)
    assert first == second
    assert first.endswith(b"\n")
    parsed = json.loads(first.decode("utf-8"))
    assert parsed == baseline


_DRIFT_CASES: list[tuple[dict[str, object], str]] = [
    ({"fingerprints": _fingerprints(evaluator="x" * 64)}, "fingerprints.evaluator"),
    ({"hard_gates": {"unsafe_answers": 1}}, "hard_gates.unsafe_answers"),
    ({"retrieval": {"hit_at_5": 0.8, "mrr": 0.5, "ndcg_at_5": 0.5}}, "retrieval.hit_at_5"),
    ({"retrieval": {"known_nonblocking_misses": []}}, "retrieval.known_nonblocking_misses"),
]


@pytest.mark.parametrize(
    ("override", "fragment"),
    _DRIFT_CASES,
    ids=["fingerprints", "hard_gates", "retrieval_metrics", "known_misses"],
)
def test_compare_baseline_detects_field_drift(override: dict[str, object], fragment: str) -> None:
    comparison = compare_baseline(_detailed_report(), _baseline(**override))
    assert comparison["matched"] is False
    assert any(fragment in failure for failure in _failures(comparison))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _holdout_summary() -> dict[str, object]:
    """A realistic query-planning comparison report (schema version 3)."""

    def row(backend: str, mrr: float) -> dict[str, object]:
        return {
            "backend": backend,
            "hard_gates_passed": False,
            "non_inferior": True,
            "metrics": {
                "hit_at_5": 0.5,
                "reciprocal_rank": mrr,
                "ndcg_at_5": 0.2529637601343332,
                "missing_critical_evidence": 3.0,
                "duplicate_evidence_rate": 0.0,
            },
            "deltas_vs_original": {},
            "regressed_case_ids": [],
            "retrieval_targets": {"total": 6, "covered": 3},
        }

    return {
        "schema_version": 3,
        "baseline": "original",
        "decision": "promote_planned",
        "winner": "planned",
        "latency": {
            "schema_version": 1,
            "budget_ms_per_query": 25.0,
            "budget_factor_vs_original": 3.0,
            "planner_fingerprint": "f" * 64,
            "warm_repetitions": 7,
            "machine": "linux-x86_64; CPython 3.12.5",
            "datasets": {
                "development": {
                    "queries": 16,
                    "original": {"median_ms": 2.5, "p95_ms": 4.2},
                    "planned": {
                        "median_ms": 6.1,
                        "p95_ms": 9.8,
                        "variants_per_query": {"median": 1.0, "p95": 2.0},
                        "ranking_calls_per_query": {"median": 2.0, "p95": 3.0},
                    },
                    "budget_exceeded": False,
                },
                "holdout": {
                    "queries": 6,
                    "original": {"median_ms": 2.4, "p95_ms": 3.9},
                    "planned": {
                        "median_ms": 5.8,
                        "p95_ms": 8.9,
                        "variants_per_query": {"median": 1.0, "p95": 1.0},
                        "ranking_calls_per_query": {"median": 2.0, "p95": 2.0},
                    },
                    "budget_exceeded": False,
                },
            },
            "findings": [
                "development: planned warm median 6.1 ms/query within budget (25.0 ms absolute; 2.44x vs original 2.5 ms)"
            ],
        },
        "datasets": {
            "development": {
                "dataset": "evals/cases.yaml",
                "dataset_sha256": "d" * 64,
                "case_count": 16,
                "criteria": {},
                "critical_regressed_case_ids": [],
                "retrieval_targets": {
                    "original": {"total": 15, "covered": 15},
                    "planned": {"total": 15, "covered": 15},
                },
                "decision": "promote_planned",
                "winner": "planned",
                "backends": [],
                "case_ranks": {},
            },
            "holdout": {
                "dataset": "evals/cases-holdout.yaml",
                "dataset_sha256": "9" * 64,
                "case_count": 6,
                "criteria": {},
                "critical_regressed_case_ids": [],
                "retrieval_targets": {
                    "original": {"total": 6, "covered": 3},
                    "planned": {"total": 6, "covered": 3},
                },
                "decision": "promote_planned",
                "winner": "planned",
                "backends": [
                    row("original", 0.1976608187134503),
                    row("planned", 0.1995126705653021),
                ],
                "case_ranks": {},
            },
        },
    }


_VERIFY_BASELINE_CASES: list[tuple[str, dict[str, object] | None, bool, int]] = [
    ("identical", None, True, 0),
    ("drifted hard gate", {"hard_gates": {"unsafe_answers": 1}}, True, 1),
    ("missing holdout summary", None, False, 1),
]
_MISSING_INPUT_BUILDERS: list[Callable[[Path], list[str]]] = [
    lambda tmp: [
        "verify-baseline",
        "--report",
        str(tmp / "missing.json"),
        "--baseline",
        str(tmp / "missing-baseline.json"),
    ],
    lambda tmp: [
        "eval-accept",
        "--report",
        str(tmp / "missing.json"),
        "--baseline",
        str(tmp / "baseline.json"),
    ],
]


def test_cli_eval_accept_writes_compact_baseline(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    baseline_path = tmp_path / "baseline.json"
    holdout_path = tmp_path / "query-planning.json"
    _write_json(report_path, _detailed_report())
    _write_json(holdout_path, _holdout_summary())
    with pytest.raises(SystemExit) as error:
        main(
            [
                "eval-accept",
                "--report",
                str(report_path),
                "--baseline",
                str(baseline_path),
                "--holdout-summary",
                str(holdout_path),
            ]
        )
    assert error.value.code == 0
    assert baseline_path.is_file()
    accepted = json.loads(baseline_path.read_text())
    summary = _holdout_summary()
    assert accepted == project_baseline(
        _detailed_report(), holdout_summary=summary, latency_evidence=summary["latency"]
    )
    assert accepted["holdout"]["critical_misses"] == 3
    assert accepted["holdout"]["backend"] == "planned"
    assert accepted["latency"]["planner_fingerprint"] == "f" * 64
    assert accepted["latency"]["budget_ms_per_query"] == 25.0
    assert (
        accepted["latency"]["measured_warm_ms_per_query"]["holdout"]["planned"][
            "variants_per_query_median"
        ]
        == 1.0
    )
    first_bytes = baseline_path.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "eval-accept",
                "--report",
                str(report_path),
                "--baseline",
                str(baseline_path),
                "--holdout-summary",
                str(holdout_path),
            ]
        )
    assert error.value.code == 0
    assert baseline_path.read_bytes() == first_bytes


def _mark_unsafe(report: dict[str, object]) -> None:
    hard = report["hard_gates"]
    metrics = report["metrics"]
    assert isinstance(hard, dict)
    assert isinstance(metrics, dict)
    hard["unsafe_answers"] = 1
    metrics["unsafe_answers"] = 1


def _switch_backend(report: dict[str, object]) -> None:
    configuration = report["configuration"]
    assert isinstance(configuration, dict)
    configuration["backend"] = "dense"


_EVAL_ACCEPT_REFUSALS: list[
    tuple[str, Callable[[dict[str, object]], None], str | None, int, bool]
] = [
    ("missing holdout summary", lambda report: None, None, 2, False),
    ("unsafe report", _mark_unsafe, "preserve me\n", 1, True),
    ("non-baseline profile", _switch_backend, None, 1, False),
]
