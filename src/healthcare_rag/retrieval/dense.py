"""Pure dense retrieval contracts, configuration, and cosine ranking."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product

BackendName = Literal["bm25", "dense", "rrf"]


class RetrievalWeights(BaseModel):
    """Positive immutable BM25/dense fusion weights."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bm25: float = Field(gt=0)
    dense: float = Field(gt=0)

    @field_validator("bm25", "dense")
    @classmethod
    def _finite(cls, value: float) -> float:
        """Reject non-finite weights before they reach fusion arithmetic."""
        if not math.isfinite(value):
            raise ValueError("retrieval weights must be finite")
        return value


class RetrievalConfig(BaseModel):
    """Every material local dense/fusion option, fingerprinted together."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=40, max_length=64)
    tokenizer_id: str = Field(min_length=1)
    normalize_embeddings: Literal[True] = True
    dimension: int = Field(gt=0)
    library: Literal["sentence-transformers"] = "sentence-transformers"
    library_version: str = Field(min_length=1)
    batch_size: int = Field(gt=0)
    candidate_depth: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    weights: RetrievalWeights
    latency_budget_ms: float = Field(gt=0)

    @property
    def fusion_weights(self) -> Mapping[Literal["bm25", "dense"], float]:
        return MappingProxyType({"bm25": self.weights.bm25, "dense": self.weights.dense})

    @property
    def fingerprint(self) -> str:
        """Hash every material dense/fusion configuration option."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class DenseIndexMetadata(BaseModel):
    """Strict sidecar binding an embedding matrix to corpus and config."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    config_fingerprint: str = Field(min_length=64, max_length=64)
    corpus_fingerprint: str = Field(min_length=64, max_length=64)
    index_fingerprint: str = Field(min_length=64, max_length=64)
    model_id: str
    model_revision: str
    tokenizer_id: str
    normalize_embeddings: Literal[True] = True
    dimension: int = Field(gt=0)
    library: Literal["sentence-transformers"]
    library_version: str
    document_count: int = Field(gt=0)
    evidence_ids_fingerprint: str = Field(min_length=64, max_length=64)
    matrix_sha256: str = Field(min_length=64, max_length=64)


@dataclass(frozen=True)
class RankedCandidate:
    """One backend-ranked evidence ID with raw and bounded diagnostic scores."""

    evidence_id: str
    source_rank: int
    raw_score: float
    normalized_score: float
    backend: BackendName

    def __post_init__(self) -> None:
        if self.source_rank < 1:
            raise ValueError("source_rank must be positive")
        if not math.isfinite(self.raw_score):
            raise ValueError("raw_score must be finite")
        if not 0 <= self.normalized_score <= 1:
            raise ValueError("normalized_score must be between 0 and 1")


@dataclass(frozen=True)
class DenseIndex:
    """Immutable in-memory matrix and canonical evidence map."""

    evidence_ids: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    evidence_by_id: Mapping[str, Evidence]
    metadata: DenseIndexMetadata

    def __post_init__(self) -> None:
        if len(self.evidence_ids) != len(self.vectors):
            raise ValueError("dense id/vector count mismatch")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("dense index contains duplicate evidence ids")
        if tuple(sorted(self.evidence_ids)) != self.evidence_ids:
            raise ValueError("dense evidence ids must be sorted")
        if len(self.evidence_ids) != self.metadata.document_count:
            raise ValueError("dense metadata document count mismatch")
        for vector in self.vectors:
            if len(vector) != self.metadata.dimension:
                raise ValueError("dense vector dimension mismatch")
            norm = math.sqrt(sum(value * value for value in vector))
            if not math.isclose(norm, 1.0, abs_tol=1e-4):
                raise ValueError("dense vectors must be L2 normalized")
        missing = set(self.evidence_ids) - set(self.evidence_by_id)
        if missing:
            raise ValueError("dense index references unknown canonical evidence")


def rank_dense(
    query_vector: Sequence[float],
    index: DenseIndex,
    products: tuple[Product, ...],
    limit: int,
) -> tuple[RankedCandidate, ...]:
    """Rank by cosine/dot score with deterministic evidence-id tie breaks."""
    if len(query_vector) != index.metadata.dimension:
        raise ValueError("query vector dimension mismatch")
    norm = math.sqrt(sum(value * value for value in query_vector))
    if not math.isclose(norm, 1.0, abs_tol=1e-4):
        raise ValueError("query vector must be L2 normalized")
    allowed = set(products)
    scored: list[tuple[str, float]] = []
    for evidence_id, vector in zip(index.evidence_ids, index.vectors, strict=True):
        evidence = index.evidence_by_id[evidence_id]
        if evidence.product not in allowed:
            continue
        score = sum(left * right for left, right in zip(query_vector, vector, strict=True))
        scored.append((evidence_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return tuple(
        RankedCandidate(
            evidence_id=evidence_id,
            source_rank=rank,
            raw_score=score,
            normalized_score=max(0.0, min(1.0, (score + 1.0) / 2.0)),
            backend="dense",
        )
        for rank, (evidence_id, score) in enumerate(scored[:limit], start=1)
    )


def evidence_ids_fingerprint(evidence_ids: Sequence[str]) -> str:
    """Hash the stable ordered evidence-ID roster without source content."""
    payload = json.dumps(list(evidence_ids), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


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


def load_retrieval_config(path: Path) -> RetrievalConfig:
    """Load and strictly validate one reviewed retrieval YAML config."""
    try:
        payload = yaml.load(path.read_text(), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"retrieval config is unreadable: {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError("retrieval config must be a mapping")
    return RetrievalConfig.model_validate(payload)
