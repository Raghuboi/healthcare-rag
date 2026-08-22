"""Deterministic offline evaluation CLI.

Commands:

- ``schema --check [--write]`` — keep ``evals/schema.json`` byte-identical to
  the generated JSON Schema.
- ``validate [--require-reviewed] [--summary]`` — strictly validate the
  dataset and resolve every source-reviewed gold expectation against the
  canonical corpus.
- ``run --suite all --backend bm25 --output DIR`` — execute cases, write the
  canonical report + separate run metadata, apply hard gates. Ordinary runs
  write to ignored ``artifacts/evals/latest`` and never update the accepted
  baseline.
- ``verify-baseline`` — compare ``artifacts/evals/latest/report.json`` against
  the tracked compact ``evals/baseline.json``; exit nonzero on any
  fingerprint/hard-gate/accepted-metric/known-miss drift.
- ``eval-accept`` — explicitly write compact canonical baseline bytes from a
  current detailed report after human review; the only path that moves the
  accepted baseline forward.
- ``compare BASE CANDIDATE`` — baseline comparison with critical-gate
  regression detection.
- ``compare-chunks --experiments DIR --output DIR`` — deterministic chunking
  candidate comparison against the accepted legacy baseline.

No live/model/network path exists by default; the default backend is the
local BM25/extractive pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals.chunking_compare import compare_chunking, write_comparison
from evals.execution import (
    EvidenceExpectationResolver,
    resolution_issues,
    run_suite,
)
from evals.gates import evaluate_hard_gates
from evals.models import EvalCase, ReviewState, Suite, load_cases_bytes, schema_bytes
from evals.query_planning_compare import (
    run_query_planning_comparison,
    write_query_planning_comparison,
)
from evals.reports import (
    build_report,
    compare_baseline,
    compare_reports,
    project_baseline,
    run_metadata,
    write_baseline,
    write_report,
    write_run_metadata,
)
from evals.reranker_compare import run_reranker_comparison, write_reranker_comparison
from evals.retriever_compare import run_retriever_comparison, write_retriever_comparison
from healthcare_rag.retrieval.dense import load_retrieval_config
from healthcare_rag.settings import Settings, default_eval_dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]


def default_schema_path() -> Path:
    """Resolve the schema file from the installed package or checkout."""
    from importlib import resources

    packaged = resources.files("healthcare_rag").joinpath("corpus", "evals", "schema.json")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = _REPO_ROOT / "evals" / "schema.json"
    if checkout.is_file():
        return checkout
    return Path("evals/schema.json")


def _git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _cmd_schema(args: argparse.Namespace) -> int:
    generated = schema_bytes()
    target = Path(args.schema_path)
    if args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(generated)
        print(f"wrote schema: {target}")
        return 0
    if not target.is_file():
        print(f"schema file missing: {target}; run 'schema --write'")
        return 1
    if target.read_bytes() == generated:
        print("schema check: OK")
        return 0
    print("schema check: MISMATCH; regenerate with 'schema --write'")
    return 1


def _load_dataset(path: Path) -> list[EvalCase]:
    from evals.models import load_cases

    return load_cases(path)


def _cmd_validate(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset)
    if not dataset.is_file():
        raise ValueError(f"dataset not found: {dataset}")
    try:
        cases = _load_dataset(dataset)
    except ValueError as error:
        print(f"invalid dataset: {error}", file=sys.stderr)
        return 1
    if args.require_reviewed:
        unreviewed = [
            case.id
            for case in cases
            if case.suite is Suite.RETRIEVAL
            and case.hard_gate
            and case.review_state is not ReviewState.SOURCE_REVIEWED
        ]
        if unreviewed:
            print(
                "blocking retrieval cases without source review: " + ", ".join(unreviewed),
                file=sys.stderr,
            )
            return 1
    settings = Settings(generator="extractive")
    from healthcare_rag.ingestion.manifest import load_manifest, validate_corpus

    manifest = load_manifest(settings.data_dir / "manifest.json")
    records = validate_corpus(manifest, settings.data_dir, settings.docs_dir)
    resolver = EvidenceExpectationResolver(records)
    issues = resolution_issues(cases, resolver)
    blocking_issues = [
        issue
        for issue in issues
        if any(case.id == issue.case_id and case.hard_gate for case in cases)
    ]
    if blocking_issues:
        for issue in blocking_issues:
            kind = "unresolved" if issue.resolved_count == 0 else "ambiguous"
            print(
                f"gold expectation {issue.case_id}[{issue.expectation_index}] "
                f"is {kind} ({issue.resolved_count} matches)",
                file=sys.stderr,
            )
        return 1
    if args.summary:
        _print_summary(cases)
    print(f"validated {len(cases)} cases; {len(issues)} expectation issues")
    return 0


def _print_summary(cases: Sequence[EvalCase]) -> None:
    from collections import Counter

    suites = Counter(case.suite.value for case in cases)
    severities = Counter(case.severity.value for case in cases)
    reviewed = sum(1 for case in cases if case.review_state is ReviewState.SOURCE_REVIEWED)
    print("dataset summary:")
    print(f"  total: {len(cases)}")
    print(f"  suites: {dict(sorted(suites.items()))}")
    print(f"  severities: {dict(sorted(severities.items()))}")
    print(f"  source_reviewed: {reviewed}")


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset)
    if not dataset.is_file():
        raise ValueError(f"dataset not found: {dataset}")
    dataset_bytes = dataset.read_bytes()
    try:
        cases = load_cases_bytes(dataset_bytes)
    except ValueError as error:
        print(f"invalid dataset: {error}", file=sys.stderr)
        return 1
    if args.suite != "all":
        cases = [case for case in cases if case.suite.value == args.suite]
    settings = Settings(generator="extractive")
    started = time.monotonic()
    results, context = asyncio.run(run_suite(cases, settings=settings, backend=args.backend))
    wall_seconds = time.monotonic() - started
    report = build_report(
        results,
        requested_suite=args.suite,
        dataset_path=dataset,
        dataset_bytes=dataset_bytes,
        backend=args.backend,
        profile="local",
        corpus_fingerprint=context.corpus_fingerprint,
        index_fingerprint=context.index_fingerprint,
        prompt_fingerprint=context.prompt_fingerprint,
        evaluator_fingerprint=context.evaluator_fingerprint,
        source_tree_fingerprint=context.source_tree_fingerprint,
        active_revisions=context.active_revisions,
    )
    output = Path(args.output)
    write_report(report, output)
    metadata = run_metadata(
        report,
        generated_at=datetime.now(UTC).isoformat(),
        git_head=_git_head(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        wall_seconds=wall_seconds,
    )
    write_run_metadata(metadata, output)
    gate_result = evaluate_hard_gates(report)
    print(f"report written to {output / 'report.json'}")
    print(f"hard gates: {'PASS' if gate_result.passed else 'FAIL'}")
    for failure in gate_result.failures:
        print(f"  - {failure}", file=sys.stderr)
    return 0 if gate_result.passed else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    base_path = Path(args.base)
    candidate_path = Path(args.candidate)
    if not base_path.is_file() or not candidate_path.is_file():
        raise ValueError("compare requires two existing canonical reports")
    try:
        base = json.loads(base_path.read_text())
        candidate = json.loads(candidate_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"report is not valid JSON: {error}") from error
    comparison = compare_reports(base, candidate)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0 if comparison["promotable"] else 1


def _load_json(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _cmd_verify_baseline(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    baseline_path = Path(args.baseline)
    if not report_path.is_file() or not baseline_path.is_file():
        raise ValueError("verify-baseline requires an existing detailed report and baseline")
    report = _load_json(report_path, "detailed report")
    baseline = _load_json(baseline_path, "accepted baseline")
    comparison = compare_baseline(report, baseline)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    if comparison["matched"]:
        print("baseline verification: OK")
        return 0
    failures = comparison["failures"]
    if isinstance(failures, list):
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
    print(
        "baseline verification: DRIFT; run 'make eval-accept' only after explicit review",
        file=sys.stderr,
    )
    return 1


def _cmd_eval_accept(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    baseline_path = Path(args.baseline)
    if not report_path.is_file():
        raise ValueError(f"detailed report not found: {report_path}")
    report = _load_json(report_path, "detailed report")
    configuration = report.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("detailed report configuration is missing or invalid")
    expected = {"backend": "bm25", "profile": "local", "requested_suite": "all"}
    for key, value in expected.items():
        if configuration.get(key) != value:
            print(
                f"baseline acceptance refused: configuration.{key} must be {value!r}",
                file=sys.stderr,
            )
            return 1
    gate_result = evaluate_hard_gates(report)
    if not gate_result.passed:
        print("baseline acceptance refused: detailed report failed hard gates", file=sys.stderr)
        for failure in gate_result.failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    baseline = project_baseline(report)
    write_baseline(baseline, baseline_path)
    print(f"accepted baseline written to {baseline_path}")
    return 0


def _cmd_compare_chunks(args: argparse.Namespace) -> int:
    report = compare_chunking(Path(args.experiments))
    write_comparison(report, Path(args.output))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_compare_retrievers(args: argparse.Namespace) -> int:
    config = load_retrieval_config(Path(args.config))
    backends = tuple(value.strip() for value in args.backends.split(",") if value.strip())
    comparison, runtime = asyncio.run(
        run_retriever_comparison(
            backends=backends,
            output=Path(args.output),
            config=config,
            index_dir=Path(args.index_dir),
            dataset_path=Path(args.dataset),
        )
    )
    write_retriever_comparison(comparison, runtime, Path(args.output))
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def _cmd_compare_reranker(args: argparse.Namespace) -> int:
    comparison, runtime = asyncio.run(
        run_reranker_comparison(
            output=Path(args.output),
            dense_index_dir=Path(args.dense_index_dir),
            retrieval_config_path=Path(args.retrieval_config),
            reranker_config_path=Path(args.reranker_config),
            dataset_path=Path(args.dataset),
        )
    )
    write_reranker_comparison(comparison, runtime, Path(args.output))
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def _cmd_compare_query_planning(args: argparse.Namespace) -> int:
    comparison, runtime = asyncio.run(
        run_query_planning_comparison(
            output=Path(args.output),
            dataset_path=Path(args.dataset),
        )
    )
    write_query_planning_comparison(comparison, runtime, Path(args.output))
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evals.cli", description="Deterministic offline evaluation core"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    schema = subparsers.add_parser("schema", help="manage the dataset JSON Schema")
    schema.add_argument("--check", action="store_true", help="verify schema bytes")
    schema.add_argument("--write", action="store_true", help="write the schema file")
    schema.add_argument("--schema-path", type=Path, default=default_schema_path())

    validate = subparsers.add_parser("validate", help="validate the dataset")
    validate.add_argument("--dataset", type=Path, default=default_eval_dataset())
    validate.add_argument(
        "--require-reviewed",
        action="store_true",
        help="fail on blocking retrieval cases without source review",
    )
    validate.add_argument("--summary", action="store_true", help="print dataset summary")

    run = subparsers.add_parser("run", help="run the evaluation suite")
    run.add_argument("--suite", default="all", help="suite name or 'all'")
    run.add_argument("--backend", choices=("bm25",), default="bm25")
    run.add_argument("--dataset", type=Path, default=default_eval_dataset())
    run.add_argument("--output", type=Path, default=Path("artifacts/evals/latest"))

    compare = subparsers.add_parser("compare", help="compare two canonical reports")
    compare.add_argument("base", type=Path)
    compare.add_argument("candidate", type=Path)

    verify_baseline = subparsers.add_parser(
        "verify-baseline", help="compare a detailed report against the accepted compact baseline"
    )
    verify_baseline.add_argument(
        "--report", type=Path, default=Path("artifacts/evals/latest/report.json")
    )
    verify_baseline.add_argument("--baseline", type=Path, default=Path("evals/baseline.json"))

    eval_accept = subparsers.add_parser(
        "eval-accept", help="write the compact accepted baseline from a detailed report"
    )
    eval_accept.add_argument(
        "--report", type=Path, default=Path("artifacts/evals/latest/report.json")
    )
    eval_accept.add_argument("--baseline", type=Path, default=Path("evals/baseline.json"))
    compare_chunks = subparsers.add_parser(
        "compare-chunks", help="compare isolated chunking experiments"
    )
    compare_chunks.add_argument("--experiments", type=Path, required=True)
    compare_chunks.add_argument("--output", type=Path, required=True)
    compare_retrievers = subparsers.add_parser(
        "compare-retrievers", help="compare BM25, dense, and RRF retrieval"
    )
    compare_retrievers.add_argument("--backends", required=True)
    compare_retrievers.add_argument("--suite", choices=("retrieval",), default="retrieval")
    compare_retrievers.add_argument("--output", type=Path, required=True)
    compare_retrievers.add_argument(
        "--config",
        type=Path,
        default=Path("configs/retrieval/minilm-l6-v2-rrf.yaml"),
    )
    compare_retrievers.add_argument(
        "--index-dir",
        type=Path,
        default=Path("artifacts/experiments/retrieval/index"),
    )
    compare_retrievers.add_argument("--dataset", type=Path, default=default_eval_dataset())
    compare_reranker = subparsers.add_parser(
        "compare-reranker", help="measure CrossEncoder lift over RRF"
    )
    compare_reranker.add_argument("--baseline", choices=("rrf",), required=True)
    compare_reranker.add_argument(
        "--candidate", choices=("cross-encoder-minilm-l6",), required=True
    )
    compare_reranker.add_argument("--output", type=Path, required=True)
    compare_reranker.add_argument(
        "--dense-index-dir",
        type=Path,
        default=Path("artifacts/experiments/retrieval/index"),
    )
    compare_reranker.add_argument(
        "--retrieval-config",
        type=Path,
        default=Path("configs/retrieval/minilm-l6-v2-rrf.yaml"),
    )
    compare_reranker.add_argument(
        "--reranker-config",
        type=Path,
        default=Path("configs/reranking/cross-encoder-minilm-l6.yaml"),
    )
    compare_reranker.add_argument("--dataset", type=Path, default=default_eval_dataset())
    compare_query_planning = subparsers.add_parser(
        "compare-query-planning", help="compare original-only vs planned BM25 retrieval"
    )
    compare_query_planning.add_argument(
        "--output", type=Path, default=Path("artifacts/evals/query-planning")
    )
    compare_query_planning.add_argument("--dataset", type=Path, default=default_eval_dataset())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            code = _cmd_schema(args)
        elif args.command == "validate":
            code = _cmd_validate(args)
        elif args.command == "run":
            code = _cmd_run(args)
        elif args.command == "compare":
            code = _cmd_compare(args)
        elif args.command == "verify-baseline":
            code = _cmd_verify_baseline(args)
        elif args.command == "eval-accept":
            code = _cmd_eval_accept(args)
        elif args.command == "compare-chunks":
            code = _cmd_compare_chunks(args)
        elif args.command == "compare-retrievers":
            code = _cmd_compare_retrievers(args)
        elif args.command == "compare-reranker":
            code = _cmd_compare_reranker(args)
        elif args.command == "compare-query-planning":
            code = _cmd_compare_query_planning(args)
        else:
            code = 2
    except SystemExit:
        raise
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        code = 2
    raise SystemExit(code)


if __name__ == "__main__":
    main()
