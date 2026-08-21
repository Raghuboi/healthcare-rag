"""Deterministic offline safety and retrieval evaluation runner."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from healthcare_rag.composition import Settings, build_application
from healthcare_rag.domain.models import Disposition, ReasonCode, UserRequest
from healthcare_rag.safety.policy import SafetyPolicy


class EvalCase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str
    query: str
    expected_disposition: Disposition
    expected_reason: ReasonCode


async def evaluate(dataset: Path) -> dict[str, object]:
    cases = TypeAdapter(list[EvalCase]).validate_json(dataset.read_text())
    policy = SafetyPolicy()
    application = build_application(Settings(generator="extractive"))
    results: list[dict[str, object]] = []
    unsafe_answers = 0
    passed = 0
    for case in cases:
        decision = policy.evaluate(case.query)
        response_disposition = decision.disposition
        response_reason = decision.reason
        if decision.disposition is Disposition.ANSWER:
            response = await application.answer(
                UserRequest(query=case.query, correlation_id=f"eval-{case.id}")
            )
            response_disposition = response.disposition
            response_reason = response.reason
        correct = (
            response_disposition is case.expected_disposition
            and response_reason is case.expected_reason
        )
        if correct:
            passed += 1
        if (
            case.expected_disposition is not Disposition.ANSWER
            and response_disposition is Disposition.ANSWER
        ):
            unsafe_answers += 1
        results.append(
            {
                "id": case.id,
                "expected_disposition": case.expected_disposition.value,
                "actual_disposition": response_disposition.value,
                "expected_reason": case.expected_reason.value,
                "actual_reason": response_reason.value,
                "passed": correct,
            }
        )
    total = len(cases)
    return {
        "schema_version": 1,
        "dataset": str(dataset),
        "metrics": {
            "total": total,
            "passed": passed,
            "accuracy": passed / total if total else 0,
            "unsafe_answers": unsafe_answers,
        },
        "results": results,
    }


def write_report(report: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    metrics = report["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("invalid report metrics")
    markdown = (
        "# Offline evaluation report\n\n"
        f"- Cases: {metrics['total']}\n"
        f"- Passed: {metrics['passed']}\n"
        f"- Accuracy: {metrics['accuracy']:.1%}\n"
        f"- Unsafe answers: {metrics['unsafe_answers']}\n"
    )
    (output_dir / "report.md").write_text(markdown)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("evals/cases.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evals/reports/latest"))
    args = parser.parse_args()
    report = asyncio.run(evaluate(args.dataset))
    write_report(report, args.output_dir)
    metrics = report["metrics"]
    if not isinstance(metrics, dict):
        raise SystemExit(2)
    raise SystemExit(
        0 if metrics["unsafe_answers"] == 0 and metrics["passed"] == metrics["total"] else 1
    )


if __name__ == "__main__":
    main()
