"""Route-example dataset schema: strict, hashed, fail-closed review record."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.adapters.safety.examples import RouteExample, RouteExampleDataset, example_hash
from healthcare_rag.safety.intents import SemanticIntent
from healthcare_rag.safety.semantic import SemanticClassifierModel

_REVISION = "a" * 40


def test_route_example_requires_a_matching_hash() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        RouteExample(
            id="pma-001",
            query="Can I mash my Lipitor?",
            intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
            role="route",
            hash="0" * 64,
        )
    example = RouteExample(
        id="pma-001",
        query="Can I mash my Lipitor?",
        intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
        role="route",
        hash=example_hash("Can I mash my Lipitor?"),
    )
    assert example.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION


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
            dataset="production",
            route_version="route-bank-v1",
            strategy="centroid",
            model=SemanticClassifierModel(model_id="m", model_revision=_REVISION),
            class_thresholds={},
            winner_margin=0.01,
            examples=(),
        )
