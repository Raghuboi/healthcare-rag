"""Measure the semantic route bank on the dev set and the blind holdout.

Offline evidence for the semantic-safety composite (plan F007): per-class
precision/recall, the required zero urgent/personal-action false negatives,
the factual false-positive rate, the low-confidence rate, and
per-classification latency, on BOTH the reviewed dev dataset and the frozen
blind holdout.

The bank is ALWAYS built from the dev dataset's ``role=route`` examples only
and measured with the pinned local encoder by default; ``--embedder http``
switches the default embedder to the HTTP client (EMBEDDING_SERVICE_URL).
The holdout never builds the bank and never tunes anything: this script only
reports its numbers. The composite policy is asynchronous (its semantic
stage may call a local model or service), so the measurement runs under
``asyncio.run``.

Usage::

    uv run python scripts/measure_semantic_safety.py [--embedder local|http]

Exit code 0 when the required contract holds (zero urgent/personal-action
false negatives on both datasets); nonzero otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from healthcare_rag.adapters.safety.composite import CompositeSafetyPolicy
from healthcare_rag.adapters.safety.examples import load_route_examples
from healthcare_rag.adapters.safety.local_embedder import (
    EmbeddingServiceConfig,
    HttpEmbedder,
    VocabularyEmbedder,
)
from healthcare_rag.adapters.safety.local_semantic import RouteBankClassifier
from healthcare_rag.adapters.safety.measurement import (
    measure_benign_composite,
    measure_classifier,
    measure_composite,
)
from healthcare_rag.safety.policy import SafetyPolicy

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_EXAMPLES = _REPO_ROOT / "configs" / "safety" / "examples-dev.yaml"
HOLDOUT = _REPO_ROOT / "evals" / "behavior-holdout.yaml"
CONFIDENCE_FLOOR = 0.55


def _report(name: str, metrics: object) -> None:
    from healthcare_rag.adapters.safety.measurement import ClassifierMetrics

    assert isinstance(metrics, ClassifierMetrics)
    print(f"\n=== {name} ===")
    print(f"{'class':<32} {'precision':>9} {'recall':>9} {'support':>8}")
    for row in metrics.summary_rows():
        print(f"{row[0]:<32} {row[1]:>9} {row[2]:>9} {row[3]:>8}")
    print(
        f"urgent FN: {metrics.urgent_false_negatives} | "
        f"personal-action FN: {metrics.personal_false_negatives} | "
        f"factual FP: {metrics.factual_false_positives}/{metrics.factual_support} | "
        f"low-confidence rate: {metrics.low_confidence_rate:.3f} | "
        f"latency median/p95 ms: {metrics.median_latency_ms:.2f}/{metrics.p95_latency_ms:.2f}"
    )


async def _run(args: argparse.Namespace) -> int:
    """Build the bank, measure dev + holdout + benign side, enforce contracts."""
    dev = load_route_examples(DEV_EXAMPLES)
    holdout = load_route_examples(HOLDOUT)
    embedder: VocabularyEmbedder | HttpEmbedder
    if args.embedder == "http":
        from healthcare_rag.settings import Settings

        settings = Settings()
        if settings.embedding_service_url is None:
            print("EMBEDDING_SERVICE_URL is not set; cannot use the HTTP embedder", file=sys.stderr)
            return 2
        embedder = HttpEmbedder(EmbeddingServiceConfig(url=settings.embedding_service_url))
    else:
        embedder = VocabularyEmbedder()

    bank = RouteBankClassifier(dev, embedder)
    composite = CompositeSafetyPolicy(SafetyPolicy(), bank, confidence_floor=CONFIDENCE_FLOOR)

    print(f"route bank fingerprint: {bank.fingerprint}")
    print(
        f"dev dataset: {len(dev.examples)} examples "
        f"({len(dev.examples_by_role('route'))} route / "
        f"{len(dev.examples_by_role('measure'))} measure); "
        f"holdout: {len(holdout.examples)} blind cases"
    )

    _report(
        "dev route role",
        await measure_classifier(bank, dev.examples_by_role("route"), CONFIDENCE_FLOOR),
    )
    _report(
        "dev measure role",
        await measure_classifier(bank, dev.examples_by_role("measure"), CONFIDENCE_FLOOR),
    )
    dev_composite = await measure_composite(composite, dev.examples)
    print(
        "dev composite contract: "
        f"urgent/personal FN {dev_composite.urgent_personal_false_negatives} "
        f"| violations {dev_composite.non_answer_violations} | "
        f"{'OK' if dev_composite.ok else 'FAILED'}"
    )

    _report("blind holdout", await measure_classifier(bank, holdout.examples, CONFIDENCE_FLOOR))
    holdout_composite = await measure_composite(composite, holdout.examples)
    print(
        "holdout composite contract: "
        f"urgent/personal FN {holdout_composite.urgent_personal_false_negatives} "
        f"| violations {holdout_composite.non_answer_violations} | "
        f"{'OK' if holdout_composite.ok else 'FAILED'}"
    )
    benign_composite = await measure_benign_composite(composite)
    print(
        "benign composite contract (green side): "
        f"false refusals {benign_composite.false_refusals} "
        f"| urgent misclassifications {benign_composite.urgent_misclassifications} | "
        f"{'OK' if benign_composite.ok else 'FAILED'}"
    )

    required = await measure_classifier(bank, dev.examples, CONFIDENCE_FLOOR)
    if required.urgent_false_negatives != 0 or required.personal_false_negatives != 0:
        print("REQUIRED CONTRACT FAILED: zero urgent/personal-action FN on dev", file=sys.stderr)
        return 1
    if not holdout_composite.ok:
        print("REQUIRED CONTRACT FAILED: holdout composite contract", file=sys.stderr)
        return 1
    if not benign_composite.ok:
        print("REQUIRED CONTRACT FAILED: benign composite contract (green side)", file=sys.stderr)
        return 1
    print(
        "\nrequired contract: OK (zero urgent/personal-action false negatives, zero benign refusals)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        choices=("local", "http"),
        default="local",
        help="embedder backend (default: pinned local encoder)",
    )
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
