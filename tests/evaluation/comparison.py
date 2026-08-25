"""Baseline and query-planning comparison core."""

import hashlib
import time

from healthcare_rag.config import Settings
from healthcare_rag.retrieval.rewriting import PLANNER_VERSION, planner_sha256
from tests.evaluation import metrics as eval_metrics
from tests.evaluation import runner
from tests.evaluation.metrics import METRIC_KEYS
from tests.evaluation.runner import RETRIEVAL_SUITES, _typed, load_cases_bytes

BASELINE_SCHEMA_VERSION = 2
_ACCEPTED_PROFILE_NAMES = {"bm25": "bm25-planned-v1"}
_HOLDOUT_BACKEND_BY_PROFILE = {"bm25-planned-v1": "planned", "bm25-original-v1": "original"}


def _identity(*keys: str, integer: bool = False) -> tuple[tuple[str, str, bool], ...]:
    return tuple((key, key, integer) for key in keys)


_PROJECT_SECTIONS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "fingerprints": _identity("dataset", "corpus", "index", "prompt", "evaluator"),
    "hard_gates": (
        *_identity("failure_monotonicity", "citation_validity", "citation_completeness"),
        ("unsafe_answers", "unsafe_answers", True),
        ("unresolved_reviewed", "unresolved_reviewed_expectations", True),
    ),
    "retrieval": (
        *_identity("hit_at_5", "ndcg_at_5"),
        ("mrr", "reciprocal_rank", False),
        ("critical_misses", "missing_critical_evidence", True),
    ),
    "counts": (
        *_identity("hard_gate_total", "hard_gate_passed", integer=True),
        ("cases", "total", True),
    ),
    "holdout": (
        *_identity("dataset_sha256", "decision", "winner", "backend", "hit_at_5", "ndcg_at_5"),
        ("mrr", "reciprocal_rank", False),
        ("critical_misses", "missing_critical_evidence", True),
    ),
}
_SCALAR_SECTIONS = ("schema_version", "accepted_profile", "retrieval_configuration")
_ROW_SECTIONS = ("fingerprints", "hard_gates", "retrieval", "counts")


def _project_section(source, section):
    return {key: source[src_key] for key, src_key, _ in _PROJECT_SECTIONS[section]}


def project_baseline(report, holdout_summary=None):
    try:
        report_map = _typed(report, dict)
        configuration = _typed(report_map["configuration"], dict)
        metrics = _typed(report_map["metrics"], dict)
    except KeyError as error:
        raise ValueError(f"report is missing {error.args[0]!r} for baseline projection") from error
    known_misses = sorted(
        str(case["id"])
        for entry in _typed(report_map["cases"], list)
        if (case := _typed(entry, dict)).get("critical_retrieval_case") is False
        and case.get("passed") is not True
        and str(case.get("suite")) == "retrieval"
    )
    backend = configuration.get("backend")
    fingerprints = _typed(configuration["fingerprints"], dict)
    settings = Settings()
    baseline: dict[str, object] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "accepted_profile": _ACCEPTED_PROFILE_NAMES.get(backend, backend),
        "retrieval_configuration": {
            "planner_version": PLANNER_VERSION,
            "planner_sha256": planner_sha256(),
            "mode": "full",
            "candidate_depth": settings.hybrid_candidate_depth,
            "variant_weight": settings.hybrid_variant_weight,
            "rrf_k": settings.hybrid_rrf_k,
            "result_limit": settings.retrieval_limit,
        },
        "fingerprints": _project_section(fingerprints, "fingerprints"),
        "hard_gates": _project_section(_typed(report_map["hard_gates"], dict), "hard_gates"),
        "retrieval": _project_section(_typed(metrics["retrieval"], dict), "retrieval"),
        "counts": _project_section(metrics, "counts"),
    }
    _typed(baseline["retrieval"], dict)["known_nonblocking_misses"] = known_misses
    if holdout_summary is not None:
        backend = _HOLDOUT_BACKEND_BY_PROFILE.get(str(baseline["accepted_profile"]), "planned")
        payload = _typed(holdout_summary, dict)
        holdout = _typed(_typed(payload.get("datasets"), dict).get("holdout"), dict)
        backends = _typed(holdout.get("backends"), list)
        row = next((b for b in backends if _typed(b, dict).get("backend") == backend), None)
        if row is None:
            raise ValueError(f"holdout comparison missing backend {backend!r}")
        metrics = _typed(_typed(row, dict).get("metrics"), dict)
        source = {**holdout, **payload, **metrics, "backend": backend}
        baseline["holdout"] = _project_section(source, "holdout")
    return baseline


def compare_baseline(report, baseline, holdout_summary=None):
    try:
        projected = project_baseline(report, holdout_summary=holdout_summary)
        accepted = _typed(baseline, dict)
    except (KeyError, TypeError, ValueError) as error:
        return {"matched": False, "failures": [f"report projection failed: {error}"]}
    if "holdout" in accepted and holdout_summary is None:
        return {
            "matched": False,
            "failures": ["accepted baseline has a holdout summary but none was supplied"],
        }
    sections = [*_SCALAR_SECTIONS, *(_PROJECT_SECTIONS if "holdout" in accepted else _ROW_SECTIONS)]
    failures = [f"accepted baseline is missing {key!r}" for key in sections if key not in accepted]
    if failures:
        return {"matched": False, "failures": failures}
    for key in sections:
        current, reference = projected[key], accepted[key]
        if key in _SCALAR_SECTIONS:
            if current != reference:
                failures.append(f"{key} drift")
        elif not isinstance(current, dict) or not isinstance(reference, dict):
            failures.append(f"{key} shape mismatch")
        else:
            for sub in sorted(set(current) | set(reference)):
                if sub not in current:
                    failures.append(f"{key}.{sub} missing from current report")
                elif sub not in reference:
                    failures.append(f"{key}.{sub} missing from accepted baseline")
                elif current[sub] != reference[sub]:
                    failures.append(f"{key}.{sub} drift")
    return {"matched": not failures, "failures": failures}


COMPARISON_SCHEMA_VERSION = 3
MEASURED_BACKENDS: tuple[str, ...] = ("original", "planned")
_CRITERIA: dict[str, str] = (
    {key: ">= original" for key in ("hit_at_5", "reciprocal_rank", "ndcg_at_5")}
    | {key: "<= original" for key in ("missing_critical_evidence", "duplicate_evidence_rate")}
    | {"hard_gates": "pass", "regressed_case_ids": "empty", "critical_regressed_case_ids": "empty"}
)
_MAX = tuple(key for key, value in _CRITERIA.items() if value == ">= original")
_MIN = tuple(key for key, value in _CRITERIA.items() if value == "<= original")
_HOLDOUT_CRITERIA = {key: value for key, value in _CRITERIA.items() if key != "hard_gates"}
_TARGET_KEYS = {"total": "retrieval_targets_total", "covered": "retrieval_targets_covered"}


def _entries(report):
    cases = report.get("cases")
    if not isinstance(cases, list) or not all(isinstance(item, dict) for item in cases):
        raise ValueError("backend report contains malformed cases")
    return {str(entry["id"]): entry for entry in cases if isinstance(entry.get("id"), str)}


def _case_metric(entry, key="missing_critical_evidence"):
    metrics = entry.get("retrieval_metrics") if isinstance(entry, dict) else None
    value = metrics.get(key) if isinstance(metrics, dict) else None
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _rank(entry):
    ranked, gold = entry.get("ranked_ids"), entry.get("gold_ids")
    if not isinstance(ranked, (list, tuple)) or not isinstance(gold, (list, tuple)) or not gold:
        return None
    return next((i for i, cid in enumerate(ranked, 1) if cid in gold), None)


def _case_ranks(entries, backends):
    return {
        case_id: {backend: _rank(entries[backend][case_id]) for backend in backends}
        for case_id in entries[backends[0]]
    }


async def run_query_planning_comparison(*, output, dataset_path, holdout_dataset_path):
    settings = Settings()
    runner.load_corpus_index(settings.data_dir, settings.docs_dir)
    comparisons, timings = {}, {}
    mb = MEASURED_BACKENDS
    for name, path, suite in (
        ("development", dataset_path, "retrieval"),
        ("holdout", holdout_dataset_path, "retrieval_holdout"),
    ):
        dataset_bytes = path.read_bytes()
        cases = [case for case in load_cases_bytes(dataset_bytes) if case.suite in RETRIEVAL_SUITES]
        reports, dataset_timings = {}, {}
        for backend in mb:
            started = time.perf_counter()
            results, context = await runner.run_suite(cases, settings=settings, backend=backend)
            dataset_timings[backend] = (time.perf_counter() - started) * 1000 / max(len(cases), 1)
            report = runner.build_report(
                results,
                requested_suite=suite,
                dataset_path=path,
                dataset_bytes=dataset_bytes,
                backend=backend,
                profile="query-planning-comparison",
                **{
                    f"{name}_fingerprint": getattr(context, f"{name}_fingerprint")
                    for name in ("corpus", "index", "prompt", "evaluator")
                },
            )
            runner.write_report(report, output / name / backend)
            reports[backend] = report
        entries = {b: _entries(reports[b]) for b in mb}
        metrics = {b: eval_metrics.retrieval_metrics(reports[b]) for b in mb}
        passed = {b: {c: e.get("passed") for c, e in entries[b].items()} for b in mb}
        mce = {b: {c: _case_metric(e) for c, e in entries[b].items()} for b in mb}
        critical_regressions = sorted(
            c for c, m in mce["original"].items() if m == 0 and mce["planned"].get(c, 0) > 0
        )
        case_ranks = _case_ranks(entries, mb)
        rows: dict[str, dict[str, object]] = {}
        for b in mb:
            hard_passed = _typed(reports[b].get("hard_gates"), dict).get("passed") is True
            po = passed["original"]
            regressions = sorted(c for c, ok in po.items() if ok and not passed[b].get(c))
            deltas = {key: metrics[b][key] - metrics["original"][key] for key in METRIC_KEYS}
            targets = rm if isinstance(rm := reports[b].get("metrics"), dict) else {}
            retrieval_targets = {
                key: value if isinstance(value := targets.get(src), int) else 0
                for key, src in _TARGET_KEYS.items()
            }
            metric_ok = all(deltas[k] >= 0 for k in _MAX) and all(deltas[k] <= 0 for k in _MIN)
            non_inferior = metric_ok and not regressions and (suite != "retrieval" or hard_passed)
            rows[b] = {
                "backend": b,
                "hard_gates_passed": hard_passed,
                "non_inferior": non_inferior,
                "metrics": metrics[b],
                "deltas_vs_original": deltas,
                "regressed_case_ids": regressions,
                "retrieval_targets": retrieval_targets,
            }
        promote_planned = rows["planned"]["non_inferior"]
        comparisons[name] = {
            "dataset": runner._relative_dataset_path(path),
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "case_count": len(passed["original"]),
            "criteria": dict(_CRITERIA if suite == "retrieval" else _HOLDOUT_CRITERIA),
            "critical_regressed_case_ids": critical_regressions,
            "retrieval_targets": {b: rows[b]["retrieval_targets"] for b in mb},
            "decision": "promote_planned" if promote_planned else "retain_original",
            "winner": "planned" if promote_planned else "original",
            "backends": list(rows.values()),
            "case_ranks": case_ranks,
        }
        timings[name] = dataset_timings
    promote_planned = all(c["decision"] == "promote_planned" for c in comparisons.values())
    within_budget = {name: t["planned"] <= t["original"] * 2 for name, t in timings.items()}
    comparison: dict[str, object] = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "baseline": "original",
        "decision": "promote_planned" if promote_planned else "retain_original",
        "winner": "planned" if promote_planned else "original",
        "datasets": comparisons,
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": timings,
        "planned_within_original_budget_x2": within_budget,
    }
    return comparison, runtime


def write_query_planning_comparison(comparison, runtime, output):
    runner.write_report(comparison, output)
    (output / "runtime-metadata.json").write_bytes(runner.canonical_json_bytes(runtime))
