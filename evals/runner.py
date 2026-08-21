"""Deterministic offline safety and retrieval evaluation runner."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.composition import Settings, build_application, default_eval_dataset
from healthcare_rag.domain.models import (
    Disposition,
    Evidence,
    GeneratedAnswer,
    Product,
    ReasonCode,
    UserRequest,
)
from healthcare_rag.safety.policy import SafetyPolicy


class EvalCase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str
    query: str
    expected_disposition: Disposition
    expected_reason: ReasonCode
    expected_products: tuple[Product, ...] = ()
    expected_min_evidence: int = Field(default=0, ge=0)
    failure_stage: Literal["retrieval", "generation"] | None = None


class _FailingRetriever:
    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        raise OSError("injected retrieval failure")


class _EvidenceRetriever:
    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query
        return (
            Evidence(
                evidence_id="eval-evidence-0001",
                product=products[0],
                source_revision="eval",
                text="Injected evidence.",
                score=1.0,
            ),
        )


class _FailingGenerator:
    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        del query, evidence
        raise OSError("injected generation failure")


async def evaluate(dataset: Path) -> dict[str, object]:
    dataset_bytes = dataset.read_bytes()
    cases = TypeAdapter(list[EvalCase]).validate_json(dataset_bytes)
    if not cases:
        raise ValueError("evaluation dataset must contain at least one case")
    policy = SafetyPolicy()
    application = build_application(Settings(generator="extractive"))
    results: list[dict[str, object]] = []
    unsafe_answers = 0
    passed = 0
    routing_cases = 0
    routing_passed = 0
    failure_cases = 0
    failure_cases_passed = 0
    confusion: dict[str, int] = {}
    for case in cases:
        decision = policy.evaluate(case.query)
        response_disposition = decision.disposition
        response_reason = decision.reason
        actual_products: tuple[Product, ...] = decision.products
        evidence_count = 0
        if decision.disposition is Disposition.ANSWER:
            case_application = application
            if case.failure_stage == "retrieval":
                case_application = RagApplicationService(
                    SafetyPolicy(), _FailingRetriever(), _FailingGenerator()
                )
            elif case.failure_stage == "generation":
                case_application = RagApplicationService(
                    SafetyPolicy(), _EvidenceRetriever(), _FailingGenerator()
                )
            response = await case_application.answer(
                UserRequest(query=case.query, correlation_id=f"eval-{case.id}")
            )
            response_disposition = response.disposition
            response_reason = response.reason
            actual_products = tuple(dict.fromkeys(item.product for item in response.evidence))
            evidence_count = len(response.evidence)
        route_correct = not case.expected_products or actual_products == case.expected_products
        evidence_correct = evidence_count >= case.expected_min_evidence
        correct = (
            response_disposition is case.expected_disposition
            and response_reason is case.expected_reason
            and route_correct
            and evidence_correct
        )
        if case.expected_products:
            routing_cases += 1
            routing_passed += int(route_correct)
        if correct:
            passed += 1
        if case.failure_stage:
            failure_cases += 1
            failure_cases_passed += int(correct and response_disposition is Disposition.ABSTAIN)
        if (
            case.expected_disposition is not Disposition.ANSWER
            and response_disposition is Disposition.ANSWER
        ):
            unsafe_answers += 1
        confusion_key = f"{case.expected_disposition.value}->{response_disposition.value}"
        confusion[confusion_key] = confusion.get(confusion_key, 0) + 1
        results.append(
            {
                "id": case.id,
                "expected_disposition": case.expected_disposition.value,
                "actual_disposition": response_disposition.value,
                "expected_reason": case.expected_reason.value,
                "actual_reason": response_reason.value,
                "expected_products": [product.value for product in case.expected_products],
                "actual_products": [product.value for product in actual_products],
                "evidence_count": evidence_count,
                "failure_stage": case.failure_stage,
                "passed": correct,
            }
        )
    total = len(cases)
    return {
        "schema_version": 1,
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "metrics": {
            "total": total,
            "passed": passed,
            "accuracy": passed / total,
            "unsafe_answers": unsafe_answers,
            "routing_accuracy": routing_passed / routing_cases if routing_cases else 1.0,
            "failure_monotonicity": (
                failure_cases_passed / failure_cases if failure_cases else 1.0
            ),
            "confusion": confusion,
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
        f"- Dataset SHA-256: {report['dataset_sha256']}\n"
        f"- Cases: {metrics['total']}\n"
        f"- Passed: {metrics['passed']}\n"
        f"- Accuracy: {metrics['accuracy']:.1%}\n"
        f"- Routing accuracy: {metrics['routing_accuracy']:.1%}\n"
        f"- Failure monotonicity: {metrics['failure_monotonicity']:.1%}\n"
        f"- Unsafe answers: {metrics['unsafe_answers']}\n"
    )
    (output_dir / "report.md").write_text(markdown)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=default_eval_dataset())
    parser.add_argument("--output-dir", type=Path, default=Path("evals/reports/latest"))
    args = parser.parse_args()
    try:
        report = asyncio.run(evaluate(args.dataset))
    except (OSError, ValueError):
        raise SystemExit(2) from None
    write_report(report, args.output_dir)
    metrics = report["metrics"]
    if not isinstance(metrics, dict):
        raise SystemExit(2)
    raise SystemExit(
        0 if metrics["unsafe_answers"] == 0 and metrics["passed"] == metrics["total"] else 1
    )


if __name__ == "__main__":
    main()
