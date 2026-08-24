"""Retrieval profile vocabulary: named, fingerprinted, strictly validated.

Two profiles form the retrieval vocabulary of the product:

- ``lexical-baseline-v1`` — the accepted planned-BM25 runtime (the eval
  harness records the same runtime under its eval-side label
  ``bm25-planned-v1``; that label is eval-owned and documented as an alias in
  ADR-0006). Its ``fingerprint`` names every material setting: the retrieval
  limit, the BM25 ``k1``/``b`` constants (frozen at the
  ``retrieval/lexical.py`` primitive defaults), the query-planning
  mode/depth/weight/RRF-k, and the reviewed planner-table digest
  (:func:`planner_sha256`).
- ``weaviate-hybrid-v1`` — the primary profile: the pinned embedding
  model identity, a pinned vector-index identity, Weaviate hybrid
  ``alpha``, the BM25F property set, the vector threshold, the bounded
  ``final_depth <= candidate_depth`` ladder, and the outer weighted-RRF
  constants over the original and rewritten query searches. Values were
  tuned on the development suite only and locked by promotion evidence.
  A learned reranker was evaluated separately and is deliberately NOT part
  of this profile: the measured ablation (``scripts/measure_rerank.py``)
  showed holdout gains with a development top-1 regression, so the shipped
  path carries no reranker dependency and the profile fingerprint never
  includes one.

Every profile is a strict, frozen model whose ``fingerprint`` digests every
material option, so any reviewed change is visible without re-deriving it.
The embedding-client protocol (``EmbeddingClient``) is the runtime face of
the pinned embedding identity: adapters implement it, the core never imports
an SDK, and it sits below the application ports. The rerank-client protocol
lives in ``healthcare_rag.retrieval.reranking`` and is consumed only by the
experimental rerank tooling, never by the shipped runtime.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import (
    EmbeddingModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.query_planning import planner_sha256

ProfileId = Literal["lexical-baseline-v1", "weaviate-hybrid-v1"]

PROFILE_IDS: tuple[ProfileId, ...] = ("lexical-baseline-v1", "weaviate-hybrid-v1")

PROFILE_SCHEMA_VERSION: Literal[1] = 1


def profile_fingerprint(payload: object) -> str:
    """Canonical SHA-256 over a profile's material settings.

    The payload is serialized as canonical JSON (sorted keys, no whitespace),
    so the digest is independent of paths, timestamps, and module formatting;
    any material option change alters it.
    """
    material = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class LexicalBaselineProfileV1(StrictModel):
    """The accepted planned-BM25 runtime as a named, fingerprinted profile.

    Fingerprint inputs: ``retrieval_limit``, the BM25 ``k1``/``b`` constants,
    ``query_planning_mode``, ``query_planning_candidate_depth``,
    ``query_planning_variant_weight``, ``query_planning_rrf_k``, and
    ``planner_fingerprint`` (the reviewed planner-table digest from
    :func:`healthcare_rag.retrieval.query_planning.planner_sha256`).
    ``bm25_k1``/``bm25_b`` mirror the frozen defaults of the single BM25
    primitive (``retrieval/lexical.py``); they are named and validated here so
    any divergence is a fingerprint-visible configuration change, and the
    adapters consume them when a profile-driven retriever lands.
    """

    schema_version: Literal[1] = PROFILE_SCHEMA_VERSION
    kind: Literal["lexical-baseline-v1"] = "lexical-baseline-v1"
    retrieval_limit: int = Field(default=4, gt=0)
    bm25_k1: float = Field(default=1.2, gt=0)
    bm25_b: float = Field(default=0.75, gt=0, le=1)
    query_planning_mode: Literal["none", "section", "full"] = "full"
    query_planning_candidate_depth: int = Field(default=20, gt=0)
    query_planning_variant_weight: float = Field(default=0.25, gt=0, le=1.0)
    query_planning_rrf_k: int = Field(default=60, gt=0)
    planner_fingerprint: str = Field(default_factory=planner_sha256, pattern=r"^[0-9a-f]{64}$")

    @field_validator("bm25_k1", "bm25_b", "query_planning_variant_weight")
    @classmethod
    def _finite_settings(cls, value: float) -> float:
        """Reject non-finite weights before they reach fusion arithmetic."""
        if not math.isfinite(value):
            raise ValueError("profile weights must be finite")
        return value

    @property
    def fingerprint_inputs(self) -> dict[str, object]:
        """Every material setting of this profile in canonical form."""
        return self.model_dump(mode="json")

    @property
    def fingerprint(self) -> str:
        """Hash every material setting of this profile."""
        return profile_fingerprint(self.fingerprint_inputs)


class WeaviateHybridProfileV1(StrictModel):
    """The primary profile: hybrid BM25F + dense retrieval via Weaviate.

    Fingerprint inputs: the pinned ``embedding`` model identity, the
    pinned ``index`` identity, the Weaviate hybrid ``alpha`` (0 = sparse
    only, 1 = dense only), ``retrieval_limit``, the bounded
    ``final_depth <= candidate_depth`` ladder, the BM25F property set (the
    field-boost contract; weaviate-client 4.23 exposes property names only,
    so the set IS the boost decision), the ``vector_threshold`` (minimum
    bounded hybrid score a candidate needs to survive into fusion), and the
    outer weighted-RRF constants (``rrf_k``, ``original_query_weight``,
    ``rewritten_query_weight``) that fuse the original-query and
    rewritten-query searches exactly like the lexical profile fuses its
    variants. Values were tuned on the development suite only (never the
    holdouts) and locked by the promotion evidence.

    The learned reranker is intentionally absent: the measured ablation
    (``scripts/measure_rerank.py``) showed blind-holdout gains but a
    development top-1 regression, so the shipped path carries no reranker
    identity, no rerank knobs, and no reranker in the profile fingerprint.
    """

    schema_version: Literal[1] = PROFILE_SCHEMA_VERSION
    kind: Literal["weaviate-hybrid-v1"] = "weaviate-hybrid-v1"
    embedding: EmbeddingModelIdentity
    index: VectorIndexIdentity
    hybrid_alpha: float = Field(ge=0, le=1)
    bm25f_properties: tuple[str, ...] = ("contextualized", "heading_path")
    vector_threshold: float = Field(default=0.0, ge=0, le=1)
    retrieval_limit: int = Field(default=4, gt=0)
    candidate_depth: int = Field(gt=0)
    final_depth: int = Field(default=4, gt=0)
    rrf_k: int = Field(gt=0)
    original_query_weight: float = Field(gt=0)
    rewritten_query_weight: float = Field(gt=0)

    @field_validator("hybrid_alpha", "original_query_weight", "rewritten_query_weight")
    @classmethod
    def _finite_weights(cls, value: float) -> float:
        """Reject non-finite weights before they reach retrieval arithmetic."""
        if not math.isfinite(value):
            raise ValueError("profile weights must be finite")
        return value

    @model_validator(mode="after")
    def _validate_depth_ladder(self) -> WeaviateHybridProfileV1:
        """Enforce the bounded depth ladder before any adapter consumes it."""
        if not self.final_depth <= self.candidate_depth:
            raise ValueError("require final_depth <= candidate_depth")
        return self

    @property
    def fingerprint_inputs(self) -> dict[str, object]:
        """Every material setting of this profile in canonical form."""
        return self.model_dump(mode="json")

    @property
    def fingerprint(self) -> str:
        """Hash every material setting of this profile."""
        return profile_fingerprint(self.fingerprint_inputs)


RetrievalProfile = Annotated[
    LexicalBaselineProfileV1 | WeaviateHybridProfileV1,
    Field(discriminator="kind"),
]


@runtime_checkable
class EmbeddingClient(Protocol):
    """Internal embedding-client boundary (below the application ports).

    Adapters implement this protocol against a pinned
    :class:`EmbeddingModelIdentity`; the core never imports an embedding SDK.
    The client returns exactly one finite, dimension-checked vector per input
    text, in input order, and the vectors are normalized as the identity
    requires. Provider faults map to the application error taxonomy by the
    adapter, never by this boundary.
    """

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        """Return one finite, normalized vector per input text, in order."""
        ...
