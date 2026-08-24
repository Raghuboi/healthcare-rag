"""Weaviate hybrid retrieval adapter and SDK gateway.

This module is the single home of the Weaviate SDK import in the repository
(provider-sdk-confinement): the SDK-backed gateway implements the
``WeaviateGateway`` protocol defined in ``ingestion/weaviate_index.py``, and
the async :class:`WeaviateHybridRetriever` implements the application
``Retriever`` port plus the ``EmbeddingClient`` protocol for the pinned
embedding identity.

Failure contracts (all fail closed, typed, and never silently serving a
stale index):

- service unavailable / auth-status errors from the SDK are translated into
  the ingestion taxonomy (``WeaviateUnavailableError`` / ``WeaviateAuthError``)
  at the gateway boundary;
- unknown exceptions (programming defects) propagate unchanged — they are
  never translated into a typed outage;
- a missing or schema-mismatched collection, or an object count that
  disagrees with the manifest, raises :class:`WeaviateSchemaError` at open
  time — a stale index is never served;
- non-finite or malformed hits raise :class:`MalformedObjectError` before any
  score reaches fusion or the application;
- task cancellation (``asyncio.CancelledError``) propagates unchanged and is
  never swallowed;
- every adapter-typed failure maps to ``RetrievalUnavailable`` at the
  ``retrieve`` port boundary so the application abstains with a stable
  reason code.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import urllib.parse
import urllib.request
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

import weaviate
from pydantic import Field, field_validator
from weaviate.classes.init import AdditionalConfig, Timeout
from weaviate.collections.classes.config import (
    Configure,
    DataType,
    Property,
    VectorDistances,
)
from weaviate.collections.classes.data import DataObject
from weaviate.collections.classes.filters import Filter
from weaviate.collections.classes.grpc import MetadataQuery
from weaviate.exceptions import (
    UnexpectedStatusCodeError,
    WeaviateBaseError,
    WeaviateConnectionError,
    WeaviateInvalidInputError,
)

from healthcare_rag.adapters.retrieval.degradation import RetryBudget
from healthcare_rag.application.errors import EmbeddingUnavailable, RetrievalUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion.weaviate_index import (
    VECTOR_NAME,
    EmbeddingDimensionError,
    EmbeddingServiceError,
    GatewayHit,
    GatewayObject,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateAuthError,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateSchemaError,
    WeaviateUnavailableError,
)
from healthcare_rag.retrieval.candidates import CandidateHit
from healthcare_rag.retrieval.fusion import reciprocal_rank_fusion
from healthcare_rag.retrieval.query_planning import (
    ORIGINAL_WEIGHT,
    RRF_K,
    VARIANT_WEIGHT,
    QueryPlanner,
)

_DATA_TYPE_MAP = {
    "text": DataType.TEXT,
    "int": DataType.INT,
    "text[]": DataType.TEXT_ARRAY,
}

_PROPERTY_NAMES = (
    "evidence_id",
    "product",
    "source_sha256",
    "source_revision",
    "page",
    "page_numbers",
    "heading_path",
    "section",
    "chunk_text",
    "contextualized",
)

# BM25F properties (the lexical index ranks the same retrieval text). The
# weaviate-client 4.23 hybrid surface exposes property NAMES only (no
# per-property weights), so both fields participate with the server-default
# equal weighting; the canonical ranking text dominates by content.
BM25F_PROPERTIES = ("contextualized", "heading_path")


class MalformedObjectError(WeaviateIndexError):
    """A live object/hit is missing required properties or has invalid scores."""


def probe_http_health(base_url: str, *, timeout: float = 2.0) -> bool:
    """Bounded fail-soft ``GET /health`` probe (200 = healthy, any body).

    Used by diagnostics (CLI doctor and MCP health) for the TEI model
    services: TEI's ``/health`` returns an empty 200 body, so the probe
    checks the status code only and never parses JSON. It never raises —
    any failure reports the stage as not healthy — and is bounded by
    ``timeout`` so diagnostics stay usable during an outage.
    """
    url = f"{base_url.rstrip('/')}/health"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return bool(response.status == 200)
    except Exception:
        return False


async def _retry_transient[T](
    attempts: int,
    base_delay: float,
    max_delay: float,
    operation: Callable[[], Awaitable[T]],
    *,
    transient: type[Exception] | tuple[type[Exception], ...],
    never_retry: Callable[[Exception], bool] | None = None,
) -> T:
    """Run ``operation`` with bounded jittered backoff on transient failures.

    Only failures of the declared ``transient`` types are retried, at most
    ``attempts`` times total (one attempt plus bounded retries). Full
    jitter (``uniform(0, cap)`` with exponential caps) keeps concurrent
    retry storms from synchronizing; every sleep is capped at ``max_delay``
    so the total retry cost stays bounded. Failures rejected by
    ``never_retry`` (for example a dimension mismatch that a retry can
    never fix) and the final transient failure propagate unchanged, so
    callers map them to typed errors — a transient failure is never
    silently converted into a success.
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return await operation()
        except transient as error:
            if never_retry is not None and never_retry(error):
                raise
            last_error = error
            if attempt + 1 < attempts:
                cap = min(max_delay, base_delay * (2**attempt))
                # S311: uniform jitter is deliberately non-cryptographic.
                await asyncio.sleep(random.uniform(0.0, cap))  # noqa: S311
    assert last_error is not None
    raise last_error


def _split_endpoint(url: str) -> tuple[str, int]:
    """Split ``host:port`` or ``scheme://host:port`` into (host, port)."""
    if "://" in url:
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname
        port = parsed.port
    else:
        host, separator, port_text = url.partition(":")
        port = int(port_text) if separator else None
    if not host or port is None:
        raise ValueError(f"endpoint URL is missing host or port: {url!r}")
    return host, port


def _translate_sdk_error(error: Exception) -> WeaviateIndexError:
    """Translate a known SDK/provider failure into the ingestion taxonomy.

    Only the known provider/network/status exception classes are typed here:
    client-side config rejection (``WeaviateInvalidInputError``), HTTP status
    errors (``UnexpectedStatusCodeError``, auth on 401/403), SDK connection
    failures (``WeaviateConnectionError`` / ``WeaviateBaseError``), and
    network/timeout faults (``OSError`` / ``TimeoutError``). Any other
    exception is a programming defect and propagates unchanged so it is never
    misreported as an outage.
    """
    if isinstance(error, WeaviateInvalidInputError):
        return WeaviateSchemaError("collection configuration was rejected by the client SDK")
    if isinstance(error, UnexpectedStatusCodeError):
        status = getattr(error, "status_code", None)
        if status in (401, 403):
            return WeaviateAuthError("weaviate rejected the connection credentials")
        return WeaviateUnavailableError(f"weaviate returned status {status}")
    if isinstance(error, (WeaviateConnectionError, WeaviateBaseError, OSError, TimeoutError)):
        return WeaviateUnavailableError("weaviate service is unreachable")
    raise error


class _GatewayOpenContract(Protocol):
    """Minimal readiness/schema/count surface shared by every retriever gateway."""

    def is_ready(self) -> bool: ...

    def collection_exists(self, name: str) -> bool: ...

    def collection_config(self, name: str) -> dict[str, object]: ...

    def count_objects(self) -> int: ...


def _verify_open_contract(
    *,
    gateway: _GatewayOpenContract | None,
    config: WeaviateIndexConfig,
    schema: MonographEvidenceSchema,
    expected_object_count: int | None,
) -> None:
    """Fail-closed readiness shared by every Weaviate retriever.

    Connection readiness, collection existence, schema identity, and the
    object count vs the expected manifest count are the same contract for
    the hybrid and the sparse-only BM25 retriever: a missing, stale, or
    schema-mismatched collection is never silently served.
    """
    if gateway is None:
        raise WeaviateUnavailableError("no gateway configured for the retriever")
    if not gateway.is_ready():
        raise WeaviateUnavailableError("weaviate is not ready")
    name = config.collection
    if not gateway.collection_exists(name):
        raise WeaviateSchemaError(f"collection {name} does not exist; run 'index reconcile' first")
    if not schema.matches_server(gateway.collection_config(name)):
        raise WeaviateSchemaError(f"collection {name} schema does not match the canonical schema")
    if expected_object_count is not None:
        count = gateway.count_objects()
        if count != expected_object_count:
            raise WeaviateSchemaError(
                f"collection {name} object count {count} disagrees with the "
                f"expected {expected_object_count}; reconcile the index"
            )


class SdkWeaviateGateway:
    """SDK-backed implementation of the ``WeaviateGateway`` protocol.

    Known SDK/network/status exceptions are translated into the ingestion
    typed taxonomy at this boundary; unknown exceptions (programming defects)
    propagate unchanged and are never reported as an outage.
    """

    def __init__(self, client: weaviate.WeaviateClient, collection: str) -> None:
        self._client = client
        self._collection_name = collection

    @classmethod
    def connect(cls, config: WeaviateIndexConfig) -> SdkWeaviateGateway:
        """Connect to a custom Weaviate endpoint from the index config.

        Connect performs SDK version/OIDC discovery and can raise raw SDK
        errors when the service is down; every SDK exception is translated
        into the typed taxonomy here so the composition root never sees an
        unexpected defect for an expected outage.
        """
        try:
            http_host, http_port = _split_endpoint(config.weaviate_http_url)
            grpc_host, grpc_port = _split_endpoint(config.weaviate_grpc_url)
            client = weaviate.connect_to_custom(
                http_host=http_host,
                http_port=http_port,
                http_secure=False,
                grpc_host=grpc_host,
                grpc_port=grpc_port,
                grpc_secure=False,
                additional_config=AdditionalConfig(
                    timeout=Timeout(
                        init=config.timeout_seconds,
                        query=config.timeout_seconds,
                        insert=config.timeout_seconds,
                    )
                ),
            )
        except Exception as error:
            raise _translate_sdk_error(error) from error
        return cls(client, config.collection)

    def _collection(self) -> Any:
        """The live collection handle (lazy; the SDK never connects here)."""
        return self._client.collections.get(self._collection_name)

    @property
    def client(self) -> weaviate.WeaviateClient:
        """The underlying SDK client (advanced operator/test access only)."""
        return self._client

    def is_ready(self) -> bool:
        """Live readiness probe (``/v1/.well-known/ready``)."""
        try:
            return bool(self._client.is_ready())
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def server_version(self) -> str:
        """Weaviate server version from ``/v1/meta``."""
        try:
            meta = self._client.get_meta()
        except Exception as error:
            raise _translate_sdk_error(error) from error
        version = meta.get("version") if isinstance(meta, dict) else None
        if not isinstance(version, str) or not version:
            raise WeaviateUnavailableError("weaviate /v1/meta carries no version")
        return version

    def collection_exists(self, name: str) -> bool:
        """True when the named collection exists."""
        try:
            return bool(self._client.collections.exists(name))
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def collection_config(self, name: str) -> dict[str, object]:
        """Minimal live collection config (only the schema-identity fields)."""
        try:
            config = self._client.collections.get(name).config.get(simple=True)
            properties = [
                {
                    "name": property_.name,
                    "data_type": str(getattr(property_.data_type, "value", property_.data_type)),
                    "index_filterable": bool(property_.index_filterable),
                    "index_searchable": bool(property_.index_searchable),
                }
                for property_ in config.properties
            ]
            vector_config: dict[str, object] = {}
            for vector_name, vector in (config.vector_config or {}).items():
                index_config = getattr(vector, "vector_index_config", None)
                distance = getattr(index_config, "distance_metric", None)
                vectorizer_config = getattr(vector, "vectorizer", None)
                vectorizer_value = getattr(vectorizer_config, "vectorizer", vectorizer_config)
                vector_config[vector_name] = {
                    "distance": getattr(distance, "value", distance),
                    "vectorizer": getattr(vectorizer_value, "value", vectorizer_value),
                }
            return {
                "class": name,
                "vectorizer": getattr(config, "vectorizer", None),
                "vector_config": vector_config,
                "properties": properties,
            }
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def create_collection(self, schema: MonographEvidenceSchema) -> None:
        """Create the canonical collection with caller-supplied vectors only."""
        try:
            self._client.collections.create(
                name=schema.class_name,
                properties=[
                    Property(
                        name=property_.name,
                        data_type=_DATA_TYPE_MAP[property_.data_type],
                        index_filterable=property_.index_filterable,
                        index_searchable=property_.index_searchable,
                    )
                    for property_ in schema.properties
                ],
                vector_config=[
                    Configure.Vectors.self_provided(
                        name=schema.vector_name,
                        vector_index_config=Configure.VectorIndex.hnsw(
                            distance_metric=VectorDistances.COSINE
                        ),
                    ),
                ],
            )
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def upsert_objects(self, objects: Sequence[GatewayObject]) -> None:
        """Idempotent batch upsert by UUID (existing UUIDs are replaced)."""
        try:
            collection = self._collection()
            payload = [
                DataObject(
                    uuid=obj.uuid,
                    properties=dict(obj.properties),
                    vector={VECTOR_NAME: list(obj.vector)} if obj.vector is not None else None,
                )
                for obj in objects
            ]
            # weaviate-client's generic data model cannot express arbitrary
            # dict properties; the runtime contract is validated by the
            # reconcile verification step.
            result = collection.data.insert_many(payload)
        except Exception as error:
            raise _translate_sdk_error(error) from error
        if result.has_errors:
            raise WeaviateIndexError(f"batch upsert failed for {len(result.errors)} objects")

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[GatewayObject, ...]:
        """Iterate every object with its canonical properties (optionally vectors)."""
        fetched: list[GatewayObject] = []
        try:
            collection = self._collection()
            for item in collection.iterator(
                include_vector=include_vectors,
                return_properties=list(_PROPERTY_NAMES),
            ):
                vector: tuple[float, ...] | None = None
                if include_vectors:
                    raw = item.vector.get(VECTOR_NAME) if isinstance(item.vector, dict) else None
                    if raw is None:
                        raise WeaviateIndexError("index object carries no monograph vector")
                    if isinstance(raw, (int, float)):
                        vector = (float(raw),)
                    else:
                        vector = tuple(float(value) for value in raw)
                fetched.append(
                    GatewayObject(
                        uuid=item.uuid,
                        properties=dict(item.properties or {}),
                        vector=vector,
                    )
                )
        except WeaviateIndexError:
            raise
        except Exception as error:
            raise _translate_sdk_error(error) from error
        return tuple(fetched)

    def delete_objects_by_id(self, ids: Sequence[object]) -> None:
        """Delete objects by UUID (used for explicit prune)."""
        if not ids:
            return
        try:
            collection = self._collection()
            collection.data.delete_many(
                where=Filter.by_id().contains_any([str(item) for item in ids])
            )
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def count_objects(self) -> int:
        """Total object count via aggregation."""
        try:
            collection = self._collection()
            total = collection.aggregate.over_all(total_count=True).total_count
        except Exception as error:
            raise _translate_sdk_error(error) from error
        if not isinstance(total, int):
            raise WeaviateUnavailableError("weaviate aggregation returned no total count")
        return total

    def hybrid_search(
        self,
        *,
        query: str,
        vector: Sequence[float],
        alpha: float,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]:
        """Hybrid (BM25F + vector) search with a deterministic product filter."""
        try:
            collection = self._collection()
            response = collection.query.hybrid(
                query=query,
                vector=list(vector),
                alpha=alpha,
                limit=limit,
                filters=Filter.by_property("product").contains_any(
                    [product.value for product in products]
                ),
                query_properties=list(query_properties),
                return_metadata=MetadataQuery(score=True, explain_score=True, distance=True),
            )
        except Exception as error:
            raise _translate_sdk_error(error) from error
        hits: list[GatewayHit] = []
        for obj in response.objects:
            metadata = obj.metadata
            score = getattr(metadata, "score", None)
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise MalformedObjectError("hybrid hit carries a non-finite score")
            distance = getattr(metadata, "distance", None)
            explain = getattr(metadata, "explain_score", None)
            hits.append(
                GatewayHit(
                    uuid=obj.uuid,
                    properties=dict(obj.properties or {}),
                    score=float(score),
                    distance=float(distance) if isinstance(distance, (int, float)) else None,
                    explain=str(explain) if explain is not None else None,
                )
            )
        return tuple(hits)

    def bm25_search(
        self,
        *,
        query: str,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]:
        """Sparse-only BM25F search over the canonical collection (no vector).

        The canonical Weaviate v4 BM25 query: keyword search over the pinned
        BM25F property set with a deterministic product filter and score
        diagnostics. This is the retrieval backend the auto capability plan
        selects when hybrid retrieval is unavailable — it never calls an
        embedding service.
        """
        try:
            collection = self._collection()
            response = collection.query.bm25(
                query=query,
                limit=limit,
                filters=Filter.by_property("product").contains_any(
                    [product.value for product in products]
                ),
                query_properties=list(query_properties),
                return_metadata=MetadataQuery(score=True, explain_score=True),
            )
        except Exception as error:
            raise _translate_sdk_error(error) from error
        hits: list[GatewayHit] = []
        for obj in response.objects:
            metadata = obj.metadata
            score = getattr(metadata, "score", None)
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise MalformedObjectError("bm25 hit carries a non-finite score")
            explain = getattr(metadata, "explain_score", None)
            hits.append(
                GatewayHit(
                    uuid=obj.uuid,
                    properties=dict(obj.properties or {}),
                    score=float(score),
                    distance=None,
                    explain=str(explain) if explain is not None else None,
                )
            )
        return tuple(hits)

    def close(self) -> None:
        """Close the underlying client (idempotent, never masks earlier failures)."""
        with contextlib.suppress(Exception):
            self._client.close()


def build_gateway(config: WeaviateIndexConfig) -> SdkWeaviateGateway:
    """Operator composition seam: build the SDK gateway from index config.

    Used by the index CLI (which cannot import adapters statically under the
    core-lower-bounds contract) and by the live integration suite; the
    weaviate SDK import remains confined to this module.
    """
    return SdkWeaviateGateway.connect(config)


class SyncEmbedder(Protocol):
    """Minimal synchronous embedding boundary used by the hybrid adapter."""

    def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]: ...


class TEIEmbeddingClient:
    """Async ``EmbeddingClient`` protocol implementation over the TEI embedder.

    Query-time embedding runs the sync TEI client in a worker thread so the
    event loop is never blocked; vectors are dimension/norm verified by the
    embedder before they reach the hybrid search.
    """

    def __init__(self, embedder: SyncEmbedder) -> None:
        self._embedder = embedder

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        """Return one finite, normalized vector per input text, in order."""
        return await asyncio.to_thread(self._embedder.embed, texts)


class HybridHit(StrictModel):
    """One validated hybrid-search hit with canonical metadata and diagnostics."""

    evidence_id: str
    product: Product
    source_sha256: str
    source_revision: str
    page_numbers: tuple[int, ...] = ()
    heading_path: tuple[str, ...] = ()
    section: str | None = None
    text: str
    source_rank: int
    raw_score: float
    normalized_score: float = Field(ge=0, le=1)
    distance: float | None = None
    explain: str | None = None

    @field_validator("raw_score")
    @classmethod
    def _finite_raw_score(cls, value: float) -> float:
        """Reject non-finite native scores before they reach any arithmetic."""
        if not math.isfinite(value):
            raise ValueError("raw_score must be finite")
        return value


def normalize_hybrid_score(raw_score: float) -> float:
    """Deterministic bounded projection of a hybrid fusion score.

    Weaviate hybrid scores are finite fusion values; the projection keeps
    the diagnostic in ``[0, 1]``: scores already in range pass through, larger
    scores are mapped with ``1 / (1 + raw)``, and negative scores clamp to 0.
    Non-finite input raises :class:`MalformedObjectError` (fail closed).
    """
    if not math.isfinite(raw_score):
        raise MalformedObjectError("hybrid score must be finite")
    if raw_score <= 0:
        return 0.0
    if raw_score <= 1:
        return raw_score
    return 1.0 / (1.0 + raw_score)


def _hit_from_gateway(hit: GatewayHit, rank: int) -> HybridHit:
    """Map one gateway hit to a validated typed hit (fail closed on malformed)."""
    properties = hit.properties
    evidence_id = properties.get("evidence_id")
    product = properties.get("product")
    chunk_text = properties.get("chunk_text")
    source_revision = properties.get("source_revision")
    if not isinstance(evidence_id, str) or not evidence_id:
        raise MalformedObjectError("hybrid hit is missing its evidence_id")
    if not isinstance(product, str) or not product:
        raise MalformedObjectError("hybrid hit is missing its product")
    if not isinstance(chunk_text, str) or not chunk_text:
        raise MalformedObjectError("hybrid hit is missing its chunk text")
    if not isinstance(source_revision, str) or not source_revision:
        raise MalformedObjectError("hybrid hit is missing its source revision")
    raw_pages = properties.get("page_numbers", ())
    if raw_pages:
        if not isinstance(raw_pages, (list, tuple)):
            raise MalformedObjectError("hybrid hit carries malformed page numbers")
        try:
            page_numbers = tuple(int(page) for page in raw_pages)
        except (TypeError, ValueError) as error:
            raise MalformedObjectError("hybrid hit carries malformed page numbers") from error
    else:
        page_numbers = ()
    heading_path = properties.get("heading_path", "")
    heading = tuple(part for part in str(heading_path).split("/") if part) if heading_path else ()
    section = properties.get("section")
    return HybridHit(
        evidence_id=evidence_id,
        product=Product(product),
        source_sha256=str(properties.get("source_sha256", "")),
        source_revision=source_revision,
        page_numbers=page_numbers,
        heading_path=heading,
        section=str(section) if section else None,
        text=chunk_text,
        source_rank=rank,
        raw_score=hit.score,
        normalized_score=normalize_hybrid_score(hit.score),
        distance=hit.distance,
        explain=hit.explain,
    )


def to_candidate(hit: HybridHit) -> CandidateHit:
    """Map a validated hit to the shared typed candidate contract."""
    return CandidateHit(
        evidence_id=hit.evidence_id,
        source="hybrid",
        source_rank=hit.source_rank,
        raw_score=hit.raw_score,
        normalized_score=hit.normalized_score,
    )


def to_evidence(hit: HybridHit) -> Evidence:
    """Map a validated hit to the application evidence contract."""
    return Evidence(
        evidence_id=hit.evidence_id,
        product=hit.product,
        source_revision=hit.source_revision,
        page_numbers=hit.page_numbers,
        section=hit.section,
        text=hit.text,
        score=hit.raw_score,
    )


def _validate_retrieval_tuning(
    *,
    retrieval_limit: int,
    candidate_depth: int,
    original_query_weight: float,
    rewritten_query_weight: float,
    query_properties: Sequence[str],
    vector_threshold: float | None = None,
) -> None:
    """Shared bounded-tuning validation for every Weaviate retriever.

    Enforces the depth ladder (``0 < retrieval_limit <= candidate_depth``),
    positive finite query weights, the bounded vector threshold when the
    retriever uses one, and a non-empty BM25F property set — identical error
    messages for the hybrid and the sparse-only retriever, so a tuning
    mistake fails closed at construction in both paths.
    """
    if retrieval_limit <= 0 or candidate_depth < retrieval_limit:
        raise ValueError("require 0 < retrieval_limit <= candidate_depth")
    for weight in (original_query_weight, rewritten_query_weight):
        if (
            not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or float(weight) <= 0
        ):
            raise ValueError("query weights must be positive finite numbers")
    if vector_threshold is not None and (
        not isinstance(vector_threshold, (int, float))
        or not math.isfinite(float(vector_threshold))
        or not 0 <= float(vector_threshold) <= 1
    ):
        raise ValueError("vector_threshold must be a finite value in [0, 1]")
    if not query_properties:
        raise ValueError("query_properties must not be empty")


def _fuse_ranked_evidence(
    rankings: Sequence[Sequence[Evidence]],
    *,
    weights: Sequence[float],
    rrf_k: int,
    candidate_depth: int,
    limit: int,
) -> tuple[Evidence, ...]:
    """Weighted-RRF fusion + truncation shared by every Weaviate retriever.

    A single ranking passes through truncated; multiple rankings (the
    original query plus planned variants) are fused with the caller's
    weights and the bounded candidate depth, then truncated to ``limit``.
    """
    if len(rankings) == 1:
        return tuple(rankings[0])[:limit]
    fused = reciprocal_rank_fusion(
        [tuple(ranking) for ranking in rankings],
        rrf_k=rrf_k,
        weights=weights,
        candidate_depth=candidate_depth,
    )
    return fused[:limit]


class WeaviateHybridRetriever:
    """Hybrid (BM25F + vector) retriever over the canonical collection.

    Construction is pure configuration; :meth:`open` performs the fail-closed
    readiness contract (connection, schema identity, object count vs the
    manifest) and must complete before any query. Every query embeds the
    query text through the pinned embedding identity, runs a hybrid search
    with the requested product filter and BM25F property set, drops
    candidates below the bounded vector threshold, and maps surviving hits
    to validated evidence with finite scores and explain diagnostics.
    """

    def __init__(
        self,
        *,
        config: WeaviateIndexConfig,
        alpha: float,
        retrieval_limit: int = 4,
        candidate_depth: int = 20,
        rrf_k: int = RRF_K,
        original_query_weight: float = ORIGINAL_WEIGHT,
        rewritten_query_weight: float = VARIANT_WEIGHT,
        vector_threshold: float = 0.0,
        query_properties: Sequence[str] = BM25F_PROPERTIES,
        planner: QueryPlanner | None = None,
        gateway: WeaviateGateway | None = None,
        embedder: SyncEmbedder | None = None,
        expected_object_count: int | None = None,
        schema: MonographEvidenceSchema | None = None,
        retry: RetryBudget | None = None,
    ) -> None:
        if (
            not isinstance(alpha, (int, float))
            or not math.isfinite(float(alpha))
            or not 0 <= float(alpha) <= 1
        ):
            raise ValueError("hybrid alpha must be a finite value in [0, 1]")
        _validate_retrieval_tuning(
            retrieval_limit=retrieval_limit,
            candidate_depth=candidate_depth,
            original_query_weight=original_query_weight,
            rewritten_query_weight=rewritten_query_weight,
            query_properties=query_properties,
            vector_threshold=vector_threshold,
        )
        self._config = config
        self._alpha = float(alpha)
        self._retrieval_limit = retrieval_limit
        self._candidate_depth = candidate_depth
        self._rrf_k = rrf_k
        self._original_weight = float(original_query_weight)
        self._rewritten_weight = float(rewritten_query_weight)
        self._vector_threshold = float(vector_threshold)
        self._query_properties = tuple(query_properties)
        self._planner = planner
        self._expected_object_count = expected_object_count
        self._schema = schema if schema is not None else MonographEvidenceSchema()
        if embedder is not None:
            self._embedder = embedder
        elif config.embedding_base_url is not None:
            self._embedder = TEIEmbedder(
                config.embedding_base_url,
                # One retry owner per dependency: the adapter's bounded
                # RetryBudget loop is the ONLY retry layer for transient
                # embedding failures, so the client itself never retries
                # (max_retries=0 = single attempt, no internal retry).
                max_retries=0,
                timeout=config.timeout_seconds,
            )
        else:
            raise ValueError("hybrid retrieval requires a configured embedding endpoint")
        self._gateway = gateway
        self._closed = False
        #: Bounded transient-retry budget (from the degradation config);
        #: schema/auth/malformed failures are never retried.
        self._retry = retry if retry is not None else RetryBudget()

    def open(self) -> None:
        """Fail-closed readiness: connect, schema identity, object count.

        Raises :class:`WeaviateSchemaError` when the collection is missing,
        its schema does not match the canonical schema, or its object count
        disagrees with the expected manifest count — a stale index is never
        silently served. The contract is shared with the sparse-only BM25
        retriever (:func:`_verify_open_contract`).
        """
        _verify_open_contract(
            gateway=self._gateway,
            config=self._config,
            schema=self._schema,
            expected_object_count=self._expected_object_count,
        )

    def close(self) -> None:
        """Close the gateway when this retriever owns it (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._gateway is not None:
            self._gateway.close()

    async def _embed_query(self, query: str) -> tuple[float, ...]:
        """Embed one query text; transient failures retried, then typed.

        The embedder already applies its own bounded retries; this adapter
        layer adds one bounded jittered retry pass over *transient*
        embedding-service failures only. A dimension mismatch
        (:class:`EmbeddingDimensionError`) is never retried — a retry can
        not fix a wrong model — and the exhaustion of every attempt maps to
        :class:`EmbeddingUnavailable` (a ``RetrievalUnavailable`` subclass)
        so the application abstains with the retrieval reason code.
        """

        async def _embed() -> tuple[float, ...]:
            vectors = await asyncio.to_thread(self._embedder.embed, (query,))
            return vectors[0]

        try:
            vectors = await _retry_transient(
                self._retry.max_attempts,
                self._retry.base_delay_seconds,
                self._retry.max_delay_seconds,
                _embed,
                transient=EmbeddingServiceError,
                never_retry=lambda error: isinstance(error, EmbeddingDimensionError),
            )
        except WeaviateIndexError as error:
            raise EmbeddingUnavailable("query embedding failed") from error
        return vectors

    async def search_hybrid(
        self,
        query: str,
        products: tuple[Product, ...],
        *,
        limit: int | None = None,
    ) -> tuple[HybridHit, ...]:
        """One hybrid search over the original query with explain diagnostics.

        The hybrid read is idempotent, so transient gateway failures
        (connection/5xx translated to :class:`WeaviateUnavailableError`)
        are retried with bounded jitter; schema, auth, and malformed-output
        failures are never retried and map to ``RetrievalUnavailable``.
        """
        if not products:
            return ()
        if self._gateway is None:
            raise WeaviateUnavailableError("no gateway configured for the retriever")
        vector = await self._embed_query(query)

        async def _search() -> tuple[GatewayHit, ...]:
            if self._gateway is None:
                raise WeaviateUnavailableError("no gateway configured for the retriever")
            # The SDK call is blocking (it can wait the full query timeout on
            # a dead connection), so it runs in a worker thread: the event
            # loop stays free and the total request budget can enforce its
            # deadline even when Weaviate hangs instead of failing fast.
            return await asyncio.to_thread(
                self._gateway.hybrid_search,
                query=query,
                vector=vector,
                alpha=self._alpha,
                limit=limit if limit is not None else self._candidate_depth,
                products=products,
                query_properties=self._query_properties,
            )

        try:
            hits = await _retry_transient(
                self._retry.max_attempts,
                self._retry.base_delay_seconds,
                self._retry.max_delay_seconds,
                _search,
                transient=WeaviateUnavailableError,
            )
        except WeaviateIndexError as error:
            raise RetrievalUnavailable("hybrid search failed") from error
        return tuple(_hit_from_gateway(hit, rank) for rank, hit in enumerate(hits, start=1))

    def _survives_threshold(self, hits: Sequence[HybridHit]) -> tuple[HybridHit, ...]:
        """Drop candidates whose bounded score sits below the vector threshold.

        The threshold prunes weak dense/hybrid matches BEFORE fusion; with
        the default ``0.0`` every finite hit survives. Dropped candidates
        never reach the fused list, so a weak tail cannot crowd out a
        stronger list.
        """
        if self._vector_threshold <= 0.0:
            return tuple(hits)
        return tuple(hit for hit in hits if hit.normalized_score >= self._vector_threshold)

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank evidence with hybrid search (optionally variant-fused)."""
        if not products:
            return ()
        try:
            rankings: list[tuple[HybridHit, ...]] = [
                self._survives_threshold(await self.search_hybrid(query, products))
            ]
            if self._planner is not None:
                plan = self._planner.plan(query)
                for variant in plan.variants:
                    variant_text = " ".join(variant.tokens)
                    rankings.append(
                        self._survives_threshold(
                            await self.search_hybrid(
                                variant_text, products, limit=self._candidate_depth
                            )
                        )
                    )
            if len(rankings) == 1:
                return tuple(to_evidence(hit) for hit in rankings[0][: self._retrieval_limit])
            weights = [self._original_weight] + [self._rewritten_weight] * (len(rankings) - 1)
            return _fuse_ranked_evidence(
                [tuple(to_evidence(hit) for hit in ranking) for ranking in rankings],
                weights=weights,
                rrf_k=self._rrf_k,
                candidate_depth=self._candidate_depth,
                limit=self._retrieval_limit,
            )
        except asyncio.CancelledError:
            raise
        except WeaviateIndexError as error:
            raise RetrievalUnavailable("weaviate retrieval failed") from error


class BM25Gateway(Protocol):
    """Gateway boundary for the sparse-only retriever (open contract + BM25).

    ``SdkWeaviateGateway`` satisfies it structurally (its ``bm25_search``
    uses the canonical Weaviate v4 ``collection.query.bm25``); offline tests
    implement it with fakes. The open-contract methods mirror
    :class:`healthcare_rag.ingestion.weaviate_index.WeaviateGateway` so the
    fail-closed readiness check is identical for both retrievers.
    """

    def is_ready(self) -> bool: ...

    def collection_exists(self, name: str) -> bool: ...

    def collection_config(self, name: str) -> dict[str, object]: ...

    def count_objects(self) -> int: ...

    def bm25_search(
        self,
        *,
        query: str,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]: ...

    def close(self) -> None: ...


class WeaviateBM25Retriever:
    """Sparse-only (BM25F) retriever over the canonical Weaviate collection.

    The auto capability plan selects this retriever when hybrid retrieval is
    unavailable (embedding service unhealthy or the index not
    hybrid-compatible): every query is one Weaviate BM25F search per planned
    variant — no embedding service is ever called — fused with the same
    weighted-RRF ladder as the hybrid retriever. The fail-closed ``open``
    contract (connection, schema identity, object count vs the manifest) and
    the bounded transient-retry budget are identical to
    :class:`WeaviateHybridRetriever`, so a stale or schema-mismatched
    collection is never served.
    """

    def __init__(
        self,
        *,
        config: WeaviateIndexConfig,
        retrieval_limit: int = 4,
        candidate_depth: int = 20,
        rrf_k: int = RRF_K,
        original_query_weight: float = ORIGINAL_WEIGHT,
        rewritten_query_weight: float = VARIANT_WEIGHT,
        query_properties: Sequence[str] = BM25F_PROPERTIES,
        planner: QueryPlanner | None = None,
        gateway: BM25Gateway | None = None,
        expected_object_count: int | None = None,
        schema: MonographEvidenceSchema | None = None,
        retry: RetryBudget | None = None,
    ) -> None:
        _validate_retrieval_tuning(
            retrieval_limit=retrieval_limit,
            candidate_depth=candidate_depth,
            original_query_weight=original_query_weight,
            rewritten_query_weight=rewritten_query_weight,
            query_properties=query_properties,
        )
        self._config = config
        self._retrieval_limit = retrieval_limit
        self._candidate_depth = candidate_depth
        self._rrf_k = rrf_k
        self._original_weight = float(original_query_weight)
        self._rewritten_weight = float(rewritten_query_weight)
        self._query_properties = tuple(query_properties)
        self._planner = planner
        self._expected_object_count = expected_object_count
        self._schema = schema if schema is not None else MonographEvidenceSchema()
        self._gateway = gateway
        self._closed = False
        self._retry = retry if retry is not None else RetryBudget()

    def open(self) -> None:
        """Fail-closed readiness: connect, schema identity, object count."""
        _verify_open_contract(
            gateway=self._gateway,
            config=self._config,
            schema=self._schema,
            expected_object_count=self._expected_object_count,
        )

    def close(self) -> None:
        """Close the gateway when this retriever owns it (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._gateway is not None:
            self._gateway.close()

    async def search_bm25(
        self,
        query: str,
        products: tuple[Product, ...],
        *,
        limit: int | None = None,
    ) -> tuple[HybridHit, ...]:
        """One BM25F search over the original query with score diagnostics.

        The read is idempotent, so transient gateway failures (connection/5xx
        translated to :class:`WeaviateUnavailableError`) are retried with
        bounded jitter; schema, auth, and malformed-output failures are never
        retried and map to ``RetrievalUnavailable``.
        """
        if not products:
            return ()
        if self._gateway is None:
            raise WeaviateUnavailableError("no gateway configured for the retriever")

        async def _search() -> tuple[GatewayHit, ...]:
            if self._gateway is None:
                raise WeaviateUnavailableError("no gateway configured for the retriever")
            # The SDK call is blocking, so it runs in a worker thread: the
            # event loop stays free and the request budget can enforce its
            # deadline even when Weaviate hangs instead of failing fast.
            return await asyncio.to_thread(
                self._gateway.bm25_search,
                query=query,
                limit=limit if limit is not None else self._candidate_depth,
                products=products,
                query_properties=self._query_properties,
            )

        try:
            hits = await _retry_transient(
                self._retry.max_attempts,
                self._retry.base_delay_seconds,
                self._retry.max_delay_seconds,
                _search,
                transient=WeaviateUnavailableError,
            )
        except WeaviateIndexError as error:
            raise RetrievalUnavailable("bm25 search failed") from error
        return tuple(_hit_from_gateway(hit, rank) for rank, hit in enumerate(hits, start=1))

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank evidence with Weaviate BM25F (optionally variant-fused)."""
        if not products:
            return ()
        try:
            rankings: list[tuple[Evidence, ...]] = [
                tuple(to_evidence(hit) for hit in await self.search_bm25(query, products))
            ]
            if self._planner is not None:
                plan = self._planner.plan(query)
                for variant in plan.variants:
                    variant_text = " ".join(variant.tokens)
                    rankings.append(
                        tuple(
                            to_evidence(hit)
                            for hit in await self.search_bm25(
                                variant_text, products, limit=self._candidate_depth
                            )
                        )
                    )
            weights = [self._original_weight] + [self._rewritten_weight] * (len(rankings) - 1)
            return _fuse_ranked_evidence(
                rankings,
                weights=weights,
                rrf_k=self._rrf_k,
                candidate_depth=self._candidate_depth,
                limit=self._retrieval_limit,
            )
        except asyncio.CancelledError:
            raise
        except WeaviateIndexError as error:
            raise RetrievalUnavailable("weaviate bm25 retrieval failed") from error
