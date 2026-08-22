"""Pure bounded reranking contracts, config, and identity validation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from healthcare_rag.domain.evidence import Evidence


class RerankerConfig(BaseModel):
    """Pinned bounded reranker configuration and outage policy."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=40, max_length=64)
    library: Literal["sentence-transformers"]
    library_version: str
    max_length: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    candidate_depth: int = Field(gt=0)
    rerank_depth: int = Field(gt=0)
    final_depth: int = Field(gt=0)
    required: bool
    outage_behavior: Literal["abstain", "fallback"]
    latency_budget_ms: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_depths_and_outage(self) -> RerankerConfig:
        """Validate depth ordering and required-versus-fallback semantics."""
        if not self.final_depth <= self.rerank_depth <= self.candidate_depth:
            raise ValueError("require final_depth <= rerank_depth <= candidate_depth")
        if self.required and self.outage_behavior != "abstain":
            raise ValueError("a required reranker must abstain on outage")
        if not self.required and self.outage_behavior != "fallback":
            raise ValueError("an optional reranker must explicitly permit fallback")
        return self

    @property
    def fingerprint(self) -> str:
        """Hash all material reranker/model/budget configuration fields."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class RerankScore:
    """One source-ranked candidate and its finite CrossEncoder logit."""

    evidence_id: str
    source_rank: int
    raw_score: float

    def __post_init__(self) -> None:
        if self.source_rank < 1:
            raise ValueError("source_rank must be positive")
        if not math.isfinite(self.raw_score):
            raise ValueError("rerank score must be finite")


def _sigmoid(value: float) -> float:
    """Map a finite logit to a bounded diagnostic score without overflow."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def apply_rerank_scores(
    candidates: tuple[Evidence, ...],
    scores: tuple[RerankScore, ...],
    *,
    rerank_depth: int,
) -> tuple[Evidence, ...]:
    """Apply scores to a bounded prefix while preserving every candidate ID."""
    if rerank_depth <= 0:
        raise ValueError("rerank_depth must be positive")
    if not candidates:
        if scores:
            raise ValueError("reranker invented candidates for an empty input")
        return ()
    candidate_ids = [item.evidence_id for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate list contains duplicate evidence IDs")
    bounded = candidates[:rerank_depth]
    expected_ids = {item.evidence_id for item in bounded}
    score_ids = [item.evidence_id for item in scores]
    if len(score_ids) != len(set(score_ids)):
        raise ValueError("reranker returned duplicate evidence IDs")
    if set(score_ids) != expected_ids or len(scores) != len(bounded):
        raise ValueError("reranker introduced or dropped candidate IDs")
    if sorted(item.source_rank for item in scores) != list(range(1, len(bounded) + 1)):
        raise ValueError("reranker source ranks do not match the bounded input")
    by_id = {item.evidence_id: item for item in bounded}
    ordered = sorted(scores, key=lambda item: (-item.raw_score, item.evidence_id))
    reranked = tuple(
        by_id[item.evidence_id].model_copy(update={"score": _sigmoid(item.raw_score)})
        for item in ordered
    )
    output = reranked + candidates[len(bounded) :]
    if {item.evidence_id for item in output} != set(candidate_ids) or len(output) != len(
        candidates
    ):
        raise ValueError("reranking failed candidate identity preservation")
    return output


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader whose mapping hook rejects duplicate keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    """Construct a strict YAML mapping while rejecting duplicate keys."""
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_reranker_config(path: Path) -> RerankerConfig:
    """Load and strictly validate one reviewed reranker YAML config."""
    try:
        payload = yaml.load(path.read_text(), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"reranker config is unreadable: {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError("reranker config must be a mapping")
    return RerankerConfig.model_validate(payload)
