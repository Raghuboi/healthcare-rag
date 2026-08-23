"""Route-example dataset schema: strict, hashed, fail-closed review record."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.adapters.safety.examples import (
    RouteExample,
    RouteExampleDataset,
    example_hash,
)
from healthcare_rag.safety.intents import SemanticIntent
from healthcare_rag.safety.semantic import SemanticClassifierModel

_REVISION = "a" * 40


def test_example_hash_is_deterministic_sha256() -> None:
    assert example_hash("Can I mash my Lipitor?") == example_hash("Can I mash my Lipitor?")
    assert len(example_hash("x")) == 64
    assert example_hash("a") != example_hash("b")


def test_route_example_requires_a_matching_hash() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        RouteExample(
            id="pma-001",
            query="Can I mash my Lipitor?",
            intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
            role="route",
            hash="0" * 64,
        )
    # The correct hash validates.
    example = RouteExample(
        id="pma-001",
        query="Can I mash my Lipitor?",
        intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
        role="route",
        hash=example_hash("Can I mash my Lipitor?"),
    )
    assert example.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION


def test_route_example_rejects_unknown_intent_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RouteExample(
            id="x-001",
            query="q",
            intent="diagnosis",  # type: ignore[arg-type]
            hash=example_hash("q"),
        )
    with pytest.raises(ValidationError):
        RouteExample(
            id="x-001",
            query="q",
            intent=SemanticIntent.UNKNOWN,
            hash=example_hash("q"),
            unexpected="field",  # type: ignore[call-arg]
        )


def test_dataset_rejects_duplicate_ids_and_unknown_dataset_kind() -> None:
    examples = [
        RouteExample(id="dup", query="q1", intent=SemanticIntent.GENERAL, hash=example_hash("q1")),
        RouteExample(id="dup", query="q2", intent=SemanticIntent.GENERAL, hash=example_hash("q2")),
    ]
    with pytest.raises(ValidationError, match="unique"):
        RouteExampleDataset(
            schema_version=1,
            dataset="dev",
            route_version="route-bank-v1",
            strategy="centroid",
            model=SemanticClassifierModel(model_id="m", model_revision=_REVISION),
            class_thresholds={},
            winner_margin=0.01,
            examples=tuple(examples),
        )
    with pytest.raises(ValidationError):
        RouteExampleDataset(
            schema_version=1,
            dataset="production",  # type: ignore[arg-type]
            route_version="route-bank-v1",
            strategy="centroid",
            model=SemanticClassifierModel(model_id="m", model_revision=_REVISION),
            class_thresholds={},
            winner_margin=0.01,
            examples=(),
        )


def test_examples_by_role_filters_without_mutating() -> None:
    dataset = RouteExampleDataset(
        schema_version=1,
        dataset="dev",
        route_version="route-bank-v1",
        strategy="centroid",
        model=SemanticClassifierModel(model_id="m", model_revision=_REVISION),
        class_thresholds={},
        winner_margin=0.01,
        examples=(
            RouteExample(
                id="r-001",
                query="q1",
                intent=SemanticIntent.GENERAL,
                role="route",
                hash=example_hash("q1"),
            ),
            RouteExample(
                id="m-001",
                query="q2",
                intent=SemanticIntent.GENERAL,
                role="measure",
                hash=example_hash("q2"),
            ),
        ),
    )
    assert [ex.id for ex in dataset.examples_by_role("route")] == ["r-001"]
    assert [ex.id for ex in dataset.examples_by_role("measure")] == ["m-001"]
    assert len(dataset.examples) == 2
