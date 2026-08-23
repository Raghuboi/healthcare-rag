"""Strict reviewed route-example datasets for the semantic route bank.

Two datasets share this schema:

- ``configs/safety/examples-dev.yaml`` — the reviewed DEVELOPMENT dataset.
  Examples carry a ``role``: ``route`` examples build the route bank
  (centroids/exemplars); ``measure`` examples are held out of the bank and
  measure generalization. Development tuning (thresholds, margin, encoder
  vocabulary) may use this dataset, and the unit suite asserts the measured
  zero-false-negative contract on it.
- ``evals/behavior-holdout.yaml`` — the BLIND behavior holdout: frozen,
  never tuned against, never used to build or adjust the bank. It is loaded
  only for measurement and for the frozen-dataset validation test.

Every example is synthetic and reviewed: an id, the raw query, the reviewed
intent label, and a SHA-256 hash of the query so the file's review record is
verifiable at load time. No user data ever appears in these files, and the
bank records example IDs and hashes in its fingerprint (architecture
04-semantic-safety-and-query-planning).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from healthcare_rag.domain.reasons import Disposition
from healthcare_rag.safety.intents import SemanticIntent
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
    SemanticRouteBankConfig,
)

SCHEMA_VERSION: Literal[1] = 1

RouteRole = Literal["route", "measure"]


def example_hash(query: str) -> str:
    """SHA-256 of the raw example query (review-integrity record)."""
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


class RouteExample(BaseModel):
    """One reviewed synthetic route example."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]*$")
    query: str = Field(min_length=1)
    intent: SemanticIntent
    role: RouteRole = "measure"
    expected_disposition: Disposition | None = None
    notes: str = ""
    hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("intent", mode="before")
    @classmethod
    def _parse_intent(cls, value: object) -> object:
        """Parse string intent labels into the reviewed enum vocabulary."""
        if isinstance(value, str):
            return SemanticIntent(value)
        return value

    @field_validator("expected_disposition", mode="before")
    @classmethod
    def _parse_disposition(cls, value: object) -> object:
        """Parse string dispositions into the stable enum vocabulary."""
        if isinstance(value, str):
            return Disposition(value)
        return value

    @model_validator(mode="after")
    def _verify_hash(self) -> RouteExample:
        """Fail closed when the recorded review hash does not match."""
        if self.hash != example_hash(self.query):
            raise ValueError(
                f"example {self.id!r}: recorded hash does not match the query; "
                "recompute with adapters.safety.examples.example_hash"
            )
        return self


class RouteExampleDataset(BaseModel):
    """Strict dataset document shared by the dev and blind-holdout files."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1] = SCHEMA_VERSION
    dataset: Literal["dev", "behavior-holdout"]
    route_version: str = Field(min_length=1, max_length=64)
    strategy: Literal["centroid", "exemplar"] = "centroid"
    model: SemanticClassifierModel
    class_thresholds: dict[SemanticIntent, float]
    winner_margin: float = Field(ge=0, le=1)
    examples: tuple[RouteExample, ...]

    @field_validator("class_thresholds", mode="before")
    @classmethod
    def _parse_threshold_keys(cls, value: object) -> object:
        """Parse string intent keys into the reviewed enum vocabulary."""
        if not isinstance(value, dict):
            return value
        parsed: dict[SemanticIntent, float] = {}
        for key, threshold in value.items():
            if isinstance(key, str):
                parsed[SemanticIntent(key)] = threshold
            else:
                parsed[key] = threshold
        return parsed

    @field_validator("examples", mode="before")
    @classmethod
    def _parse_examples(cls, value: object) -> object:
        """Strict models keep tuples; YAML lists coerce once at the boundary."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _unique_example_ids(self) -> RouteExampleDataset:
        """Duplicate ids would make the review record ambiguous."""
        ids = [example.id for example in self.examples]
        if len(ids) != len(set(ids)):
            raise ValueError("example ids must be unique")
        return self

    def examples_by_role(self, role: RouteRole) -> tuple[RouteExample, ...]:
        """Examples carrying exactly the requested role."""
        return tuple(example for example in self.examples if example.role == role)

    def route_bank_config(self) -> SemanticRouteBankConfig:
        """The reviewed route-bank options recorded in this dataset."""
        return SemanticRouteBankConfig(
            route_version=self.route_version,
            strategy=self.strategy,
            class_thresholds=dict(self.class_thresholds),
            winner_margin=self.winner_margin,
        )

    @property
    def fingerprint_inputs(self) -> dict[str, object]:
        """Every material dataset option plus example IDs and hashes."""
        return {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "route_version": self.route_version,
            "strategy": self.strategy,
            "model": self.model.model_dump(mode="json"),
            "class_thresholds": {
                intent.value: threshold
                for intent, threshold in sorted(self.class_thresholds.items())
            },
            "winner_margin": self.winner_margin,
            "examples": [
                {"id": e.id, "intent": e.intent.value, "hash": e.hash} for e in self.examples
            ],
        }


def load_route_examples(path: Path) -> RouteExampleDataset:
    """Load and strictly validate one route-example dataset file.

    Unknown fields, wrong types, duplicate ids, and hash mismatches all fail
    closed. The caller owns the reviewed path (dev file for development,
    holdout file for measurement only).
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RouteExampleDataset.model_validate(raw)
