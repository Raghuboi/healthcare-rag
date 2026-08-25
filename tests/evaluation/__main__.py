"""Deterministic offline evaluation CLI; ``run`` is the default command."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from healthcare_rag.config import Settings
from tests.evaluation.comparison import (
    compare_baseline,
    project_baseline,
    run_query_planning_comparison,
    write_query_planning_comparison,
)
from tests.evaluation.runner import (
    CASES_ROOT,
    EVAL_ROOT,
    RETRIEVAL_HOLDOUT_V1,
    build_report,
    catalog_summary,
    development_dataset_bytes,
    evaluate_hard_gates,
    load_cases_bytes,
    run_suite,
    write_report,
)

_DEFAULT_OUTPUT = Path("artifacts/evals/latest")
_DEFAULT_COMPARE_OUTPUT = Path("artifacts/evals/query-planning")


def _cmd_run(args: argparse.Namespace) -> int:
    dataset_bytes = (
        args.dataset.read_bytes() if args.dataset is not None else development_dataset_bytes()
    )
    try:
        cases = load_cases_bytes(dataset_bytes)
    except ValueError as error:
        print(f"invalid dataset: {error}", file=sys.stderr)
        return 1
    if args.suite != "all":
        cases = [case for case in cases if case.suite.value == args.suite]
    settings = Settings(app_mode="reference") if args.backend == "reference" else Settings()
    results, context = asyncio.run(run_suite(cases, settings=settings, backend=args.backend))
    dataset_path = Path("tests/evaluation/cases") if args.dataset is None else args.dataset
    report = build_report(
        results,
        requested_suite=args.suite,
        dataset_path=dataset_path,
        dataset_bytes=dataset_bytes,
        backend=args.backend,
        profile="reference" if args.backend == "reference" else "offline-bm25",
        corpus_fingerprint=context.corpus_fingerprint,
        index_fingerprint=context.index_fingerprint,
        prompt_fingerprint=context.prompt_fingerprint,
        evaluator_fingerprint=context.evaluator_fingerprint,
    )
    write_report(report, Path(args.output))
    print(f"report written to {Path(args.output) / 'report.json'}")
    if cases and all(case.case_type == "retrieval" for case in cases):
        print("retrieval benchmark: recorded (not an authority hard gate)")
        return 0
    gate_result = evaluate_hard_gates(report)
    print(f"hard gates: {'PASS' if gate_result.passed else 'FAIL'}")
    for failure in gate_result.failures:
        print(f"  - {failure}", file=sys.stderr)
    return 0 if gate_result.passed else 1


def _load_json(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _cmd_verify_baseline(args: argparse.Namespace) -> int:
    report_path, baseline_path = Path(args.report), Path(args.baseline)
    if not report_path.is_file() or not baseline_path.is_file():
        raise ValueError("verify-baseline requires an existing detailed report and baseline")
    report = _load_json(report_path, "detailed report")
    baseline = _load_json(baseline_path, "accepted baseline")
    holdout_path = Path(args.holdout_summary)
    holdout_summary = (
        _load_json(holdout_path, "query-planning comparison") if holdout_path.is_file() else None
    )
    comparison = compare_baseline(report, baseline, holdout_summary=holdout_summary)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    if comparison["matched"]:
        print("baseline verification: OK")
        return 0
    failures = comparison["failures"]
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    print("baseline verification: DRIFT; accepted baseline moves only by review", file=sys.stderr)
    return 1


def _cmd_eval_accept(args: argparse.Namespace) -> int:
    report = _load_json(Path(args.report), "detailed report")
    holdout = _load_json(Path(args.holdout_summary), "query-planning comparison")
    gates = report.get("hard_gates")
    if not isinstance(gates, dict) or gates.get("passed") is not True:
        raise ValueError("eval-accept requires a report with passing hard gates")
    baseline = project_baseline(report, holdout_summary=holdout)
    path = Path(args.baseline)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    print(f"accepted baseline written to {path}")
    return 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    summary = catalog_summary(CASES_ROOT)
    print("dataset catalog fingerprints (tests/evaluation/cases/):")
    for fp in summary.fingerprints:
        print(f"  {fp.name:<28} sha256 {fp.sha256}  cases {fp.case_count}")
    print(f"combined (registry order): {summary.combined_sha256}")
    if summary.duplicate_ids:
        print(f"DUPLICATE CASE IDS: {', '.join(summary.duplicate_ids)}", file=sys.stderr)
    for case_id, query, location in summary.duplicate_query_rows:
        print(f"duplicate query text: {case_id}: {query!r} ({location})")
    if summary.blind_leaks:
        print("BLIND HOLDOUT LEAKS (query text also present in a dev dataset):", file=sys.stderr)
        for case_id, query, location in summary.blind_leaks:
            print(f"  {case_id}: {query!r} ({location})", file=sys.stderr)
    if args.check and (summary.duplicate_ids or summary.blind_leaks):
        print("fingerprint check: FAILED", file=sys.stderr)
        return 1
    print("fingerprint check: OK")
    return 0


def _cmd_compare_query_planning(args: argparse.Namespace) -> int:
    comparison, runtime = asyncio.run(
        run_query_planning_comparison(
            output=Path(args.output),
            dataset_path=Path(args.dataset),
            holdout_dataset_path=Path(args.holdout_dataset),
        )
    )
    write_query_planning_comparison(comparison, runtime, Path(args.output))
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


_OPTIONS: dict[str, tuple[tuple[str, dict[str, object]], ...]] = {
    "run": (
        ("--suite", {"default": "all", "help": "suite name or 'all'"}),
        ("--backend", {"choices": ("bm25", "reference"), "default": "bm25", "help": "backend"}),
        ("--dataset", {"type": Path, "default": None, "help": "override the development dataset"}),
        ("--output", {"type": Path, "default": _DEFAULT_OUTPUT}),
    ),
    "verify-baseline": (
        ("--report", {"type": Path, "default": _DEFAULT_OUTPUT / "report.json"}),
        ("--baseline", {"type": Path, "default": EVAL_ROOT / "baseline.json"}),
        ("--holdout-summary", {"type": Path, "default": _DEFAULT_COMPARE_OUTPUT / "report.json"}),
    ),
    "fingerprint": (
        ("--check", {"action": "store_true", "help": "exit nonzero on integrity violations"}),
    ),
    "compare-query-planning": (
        ("--output", {"type": Path, "default": _DEFAULT_COMPARE_OUTPUT}),
        ("--dataset", {"type": Path, "default": EVAL_ROOT / "cases" / "retrieval.yaml"}),
        ("--holdout-dataset", {"type": Path, "default": CASES_ROOT / RETRIEVAL_HOLDOUT_V1}),
    ),
}
_OPTIONS["eval-accept"] = _OPTIONS["verify-baseline"]

_COMMANDS: dict[str, tuple[object, str]] = {
    "run": (_cmd_run, "run the development evaluation suite"),
    "verify-baseline": (_cmd_verify_baseline, "verify a report against the accepted baseline"),
    "eval-accept": (_cmd_eval_accept, "write a human-reviewed report as the accepted baseline"),
    "fingerprint": (_cmd_fingerprint, "print dataset-catalog fingerprints and integrity checks"),
    "compare-query-planning": (
        _cmd_compare_query_planning,
        "compare original vs planned BM25 retrieval",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tests.evaluation", description="Deterministic offline evaluation core"
    )
    subparsers = parser.add_subparsers(dest="command")
    for name, (_handler, help_text) in _COMMANDS.items():
        subparser = subparsers.add_parser(name, help=help_text)
        for option, kwargs in _OPTIONS[name]:
            subparser.add_argument(option, **kwargs)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return main(["run", *(argv or [])])
    try:
        code = _COMMANDS[args.command][0](args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        code = 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
