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
- ``weaviate-hybrid-reranked-v1`` — the primary profile: pinned
  embedding/reranker model identities, a pinned vector-index identity,
  Weaviate hybrid ``alpha``, the BM25F property set, the vector threshold,
  the outer weighted-RRF constants over the original and rewritten query
  searches, and the bounded ``final_depth <= rerank_depth <= candidate_depth``
  ladder. Values were tuned on the development suite only and locked by
  promotion evidence. The rerank stage (F010) blends the normalized learned
  score with a linear position prior over the fused order
  (``rerank_blend_weight``/``rerank_blend_mode``), protects an exact
  high-confidence top hit from demotion below the citation floor
  (``top_rank_protection``/``top_rank_min_exact_tokens``), and bounds
  evidence diversity (``diversity_max_per_section``/``_per_page``/
  ``preserve_top_n``); every knob is fingerprinted.

Every profile is a strict, frozen model whose ``fingerprint`` digests every
material option, so any reviewed change is visible without re-deriving it.
The embedding-client protocol (``EmbeddingClient``) is the runtime face of
the pinned embedding identity: adapters implement it, the core never imports
an SDK, and it sits below the application ports. The rerank-client protocol
lives in ``healthcare_rag.retrieval.reranking``.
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
    RerankerModelIdentity,
    VectorIndexIdentity,
)
from healthcare_rag.retrieval.query_planning import planner_sha256

ProfileId = Literal["lexical-baseline-v1", "weaviate-hybrid-reranked-v1"]

PROFILE_IDS: tuple[ProfileId, ...] = ("lexical-baseline-v1", "weaviate-hybrid-reranked-v1")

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


class WeaviateHybridRerankedProfileV1(StrictModel):
    """The primary profile: hybrid BM25F + dense retrieval via Weaviate.

    Fingerprint inputs: the pinned ``embedding``/``reranker`` model
    identities, the pinned ``index`` identity, the Weaviate hybrid ``alpha``
    (0 = sparse only, 1 = dense only), ``retrieval_limit``, the bounded
    ``candidate_depth >= rerank_depth >= final_depth`` ladder, the BM25F
    property set (the field-boost contract; weaviate-client 4.23 exposes
    property names only, so the set IS the boost decision), the
    ``vector_threshold`` (minimum bounded hybrid score a candidate needs to
    survive into fusion), and the outer weighted-RRF constants (``rrf_k``,
    ``rrf_k``, ``original_query_weight``, ``rewritten_query_weight``) that
    fuse the original-query and rewritten-query searches exactly like the
    lexical profile fuses its variants, plus the learned-reranking contract:
    the ``rerank_depth``/``final_depth`` ladder (widened from the
    service limit so the stage reranks a bounded superset and returns the
    final diverse window), the blend weight and mode, the top-rank
    protection toggle and exact-token floor, and the diversity caps.
    Values were tuned on the development suite only (never the holdouts)
    and locked by the promotion evidence.
    """

    schema_version: Literal[1] = PROFILE_SCHEMA_VERSION
    kind: Literal["weaviate-hybrid-reranked-v1"] = "weaviate-hybrid-reranked-v1"
    embedding: EmbeddingModelIdentity
    reranker: RerankerModelIdentity
    index: VectorIndexIdentity
    hybrid_alpha: float = Field(ge=0, le=1)
    bm25f_properties: tuple[str, ...] = ("contextualized", "heading_path")
    vector_threshold: float = Field(default=0.0, ge=0, le=1)
    retrieval_limit: int = Field(default=4, gt=0)
    candidate_depth: int = Field(gt=0)
    rerank_depth: int = Field(default=8, gt=0)
    final_depth: int = Field(default=4, gt=0)
    # Learned-reranking blend and diversity contract (F010): the rerank stage
    # blends the normalized learned score with a linear position prior over
    # the fused order, protects an exact high-confidence top hit from being
    # demoted below the citation floor (final_depth), and bounds evidence
    # diversity by content hash and section/page caps. Every knob is
    # fingerprinted, so a reviewed change is visible without re-deriving it.
    rerank_blend_weight: float = Field(default=0.6, gt=0, le=1)
    rerank_blend_mode: Literal["position-linear"] = "position-linear"
    top_rank_protection: bool = True
    top_rank_min_exact_tokens: int = Field(default=1, ge=1)
    diversity_max_per_section: int = Field(default=2, gt=0)
    diversity_max_per_page: int = Field(default=2, gt=0)
    diversity_preserve_top_n: int = Field(default=1, gt=0)
    rrf_k: int = Field(gt=0)
    original_query_weight: float = Field(gt=0)
    rewritten_query_weight: float = Field(gt=0)

    @field_validator(
        "hybrid_alpha",
        "original_query_weight",
        "rewritten_query_weight",
        "rerank_blend_weight",
    )
    @classmethod
    def _finite_weights(cls, value: float) -> float:
        """Reject non-finite weights before they reach retrieval arithmetic."""
        if not math.isfinite(value):
            raise ValueError("profile weights must be finite")
        return value

    @model_validator(mode="after")
    def _validate_depth_ladder(self) -> WeaviateHybridRerankedProfileV1:
        """Enforce the bounded depth ladder before any adapter consumes it."""
        if not self.final_depth <= self.rerank_depth <= self.candidate_depth:
            raise ValueError("require final_depth <= rerank_depth <= candidate_depth")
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
    LexicalBaselineProfileV1 | WeaviateHybridRerankedProfileV1,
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
