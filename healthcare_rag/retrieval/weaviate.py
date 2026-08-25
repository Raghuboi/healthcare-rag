"""Weaviate connect, BM25, hybrid, filters, and hit mapping. The SDK-backed query
gateway lives here; the index-admin gateway lives in `retrieval/indexing.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import urllib.parse
import urllib.request
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import weaviate
from pydantic import Field, field_validator
from weaviate.classes.init import AdditionalConfig, Timeout
from weaviate.collections.classes.filters import Filter
from weaviate.collections.classes.grpc import MetadataQuery
from weaviate.collections.classes.internal import QueryReturn
from weaviate.collections.classes.types import WeaviateField

from healthcare_rag.application.errors import EmbeddingUnavailableError, RetrievalUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.retrieval.candidates import CandidateHit
from healthcare_rag.retrieval.embedding import (
    EmbeddingDimensionError,
    EmbeddingServiceError,
    SyncEmbedder,
    TEIEmbedder,
)
from healthcare_rag.retrieval.indexing import (
    GatewayHit,
    MonographEvidenceSchema,
    SdkIndexGateway,
    WeaviateGateway,
    WeaviateIndexConfig,
    WeaviateIndexError,
    WeaviateSchemaError,
    WeaviateUnavailableError,
    _translate_sdk_error,
)
from healthcare_rag.retrieval.ranking import reciprocal_rank_fusion
from healthcare_rag.retrieval.retry import RetryBudget
from healthcare_rag.retrieval.rewriting import (
    ORIGINAL_WEIGHT,
    RRF_K,
    VARIANT_WEIGHT,
    QueryPlanner,
)

# BM25F properties (the lexical index ranks the same retrieval text). The
# weaviate-client 4.23 hybrid surface exposes property NAMES only (no
# per-property weights), so both fields participate with the server-default
# equal weighting; the canonical ranking text dominates by content.
BM25F_PROPERTIES = ("contextualized", "heading_path")


class MalformedObjectError(WeaviateIndexError):
    """A live object/hit is missing required properties or has invalid scores."""


async def _retry_transient[T](
    attempts: int,
    base_delay: float,
    max_delay: float,
    operation: Callable[[], Awaitable[T]],
    *,
    transient: type[Exception] | tuple[type[Exception], ...],
    never_retry: Callable[[Exception], bool] | None = None,
) -> T:
    """Run `operation` with bounded jittered backoff on transient failures."""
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
    """Split host:port or scheme://host:port into (host, port)."""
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
    """Fail-closed readiness: connect, schema identity, object count."""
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


def _hits_from_response(
    response: QueryReturn[Mapping[str, WeaviateField], None], *, include_distance: bool
) -> tuple[GatewayHit, ...]:
    """Map one gateway query response into validated hits (finite scores)."""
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
                distance=float(distance)
                if include_distance and isinstance(distance, (int, float))
                else None,
                explain=str(explain) if explain is not None else None,
            )
        )
    return tuple(hits)


class SdkWeaviateGateway(SdkIndexGateway):
    """SDK-backed query/connect gateway over the canonical collection."""

    def __init__(self, client: weaviate.WeaviateClient, collection: str) -> None:
        super().__init__(client, collection)

    @classmethod
    def connect(cls, config: WeaviateIndexConfig) -> SdkWeaviateGateway:
        """Connect to a custom Weaviate endpoint from the index config."""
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
        return _hits_from_response(response, include_distance=True)

    def bm25_search(
        self,
        *,
        query: str,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]:
        """Sparse-only BM25F search over the canonical collection (no vector)."""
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
        return _hits_from_response(response, include_distance=False)

    def close(self) -> None:
        """Close the underlying client (idempotent, never masks earlier failures)."""
        with contextlib.suppress(Exception):
            self._client.close()


def build_gateway(config: WeaviateIndexConfig) -> SdkWeaviateGateway:
    """Build the SDK-backed query gateway from an index config."""
    return SdkWeaviateGateway.connect(config)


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
    """Normalize a hybrid score into a displayable [0,1] score."""
    if not math.isfinite(raw_score):
        raise MalformedObjectError("hybrid score must be finite")
    if raw_score <= 0:
        return 0.0
    if raw_score <= 1:
        return raw_score
    return 1.0 / (1.0 + raw_score)


def _hit_from_gateway(hit: GatewayHit, rank: int) -> HybridHit:
    """Map one validated gateway hit into a candidate hit."""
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
    """Map one ranked hit into a candidate for the retriever."""
    return CandidateHit(
        evidence_id=hit.evidence_id,
        source="hybrid",
        source_rank=hit.source_rank,
        raw_score=hit.raw_score,
        normalized_score=hit.normalized_score,
    )


def to_evidence(hit: HybridHit) -> Evidence:
    """Map one ranked hit into domain evidence."""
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
    """Shared bounded-tuning validation for every Weaviate retriever."""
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
    """Weighted RRF fusion of ranked evidence lists."""
    if len(rankings) == 1:
        return tuple(rankings[0])[:limit]
    fused = reciprocal_rank_fusion(
        [tuple(ranking) for ranking in rankings],
        rrf_k=rrf_k,
        weights=weights,
        candidate_depth=candidate_depth,
    )
    return fused[:limit]


class _WeaviateRetriever:
    """Shared open/close/retry/fusion state for both Weaviate retrievers."""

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
        gateway: WeaviateGateway | BM25Gateway | None = None,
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
        #: Bounded transient-retry budget (from the degradation config);
        #: schema/auth/malformed failures are never retried.
        self._retry = retry if retry is not None else RetryBudget()
        self._failure_message = "weaviate retrieval failed"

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

    async def _search_with_retry(
        self, operation: Callable[[], Awaitable[tuple[GatewayHit, ...]]]
    ) -> tuple[GatewayHit, ...]:
        """One idempotent gateway read with bounded jittered retry, then typed mapping."""
        try:
            return await _retry_transient(
                self._retry.max_attempts,
                self._retry.base_delay_seconds,
                self._retry.max_delay_seconds,
                operation,
                transient=WeaviateUnavailableError,
            )
        except WeaviateIndexError as error:
            raise RetrievalUnavailableError(self._failure_message) from error

    async def _ranked_hits(
        self, query: str, products: tuple[Product, ...], limit: int | None
    ) -> tuple[HybridHit, ...]:
        """One query's validated, ranked hits (subclass hook)."""
        raise NotImplementedError

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank evidence with the retriever's search (optionally variant-fused)."""
        if not products:
            return ()
        try:
            rankings: list[tuple[HybridHit, ...]] = [await self._ranked_hits(query, products, None)]
            if self._planner is not None:
                plan = self._planner.plan(query)
                for variant in plan.variants:
                    variant_text = " ".join(variant.tokens)
                    rankings.append(
                        await self._ranked_hits(variant_text, products, self._candidate_depth)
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
            raise RetrievalUnavailableError(self._failure_message) from error


class WeaviateHybridRetriever(_WeaviateRetriever):
    """Hybrid (BM25F + vector) retriever over the canonical collection."""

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
        super().__init__(
            config=config,
            retrieval_limit=retrieval_limit,
            candidate_depth=candidate_depth,
            rrf_k=rrf_k,
            original_query_weight=original_query_weight,
            rewritten_query_weight=rewritten_query_weight,
            query_properties=query_properties,
            planner=planner,
            gateway=gateway,
            expected_object_count=expected_object_count,
            schema=schema,
            retry=retry,
        )
        self._alpha = float(alpha)
        self._vector_threshold = float(vector_threshold)
        if embedder is not None:
            self._embedder = embedder
        elif config.embedding_base_url is not None:
            self._embedder = TEIEmbedder(
                config.embedding_base_url,
                # One retry owner per dependency: the adapter's bounded
                # RetryBudget loop is the ONLY retry layer for transient
                # embedding failures, so the client itself never retries.
                max_retries=0,
                timeout=config.timeout_seconds,
            )
        else:
            raise ValueError("hybrid retrieval requires a configured embedding endpoint")

    async def _embed_query(self, query: str) -> tuple[float, ...]:
        """Embed one query text; transient failures retried, then typed."""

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
            raise EmbeddingUnavailableError("query embedding failed") from error
        return vectors

    async def search_hybrid(
        self,
        query: str,
        products: tuple[Product, ...],
        *,
        limit: int | None = None,
    ) -> tuple[HybridHit, ...]:
        """One hybrid search over the original query with explain diagnostics."""
        if not products:
            return ()
        gateway = self._gateway
        if not isinstance(gateway, WeaviateGateway):
            raise WeaviateUnavailableError("no gateway configured for the retriever")
        vector = await self._embed_query(query)

        async def _search() -> tuple[GatewayHit, ...]:
            # The SDK call is blocking (it can wait the full query timeout on
            # a dead connection), so it runs in a worker thread: the event
            # loop stays free and the total request budget can enforce its
            # deadline even when Weaviate hangs instead of failing fast.
            return await asyncio.to_thread(
                gateway.hybrid_search,
                query=query,
                vector=vector,
                alpha=self._alpha,
                limit=limit if limit is not None else self._candidate_depth,
                products=products,
                query_properties=self._query_properties,
            )

        hits = await self._search_with_retry(_search)
        return tuple(_hit_from_gateway(hit, rank) for rank, hit in enumerate(hits, start=1))

    def _survives_threshold(self, hits: Sequence[HybridHit]) -> tuple[HybridHit, ...]:
        """Drop candidates whose bounded score sits below the vector threshold."""
        if self._vector_threshold <= 0.0:
            return tuple(hits)
        return tuple(hit for hit in hits if hit.normalized_score >= self._vector_threshold)

    async def _ranked_hits(
        self, query: str, products: tuple[Product, ...], limit: int | None
    ) -> tuple[HybridHit, ...]:
        return self._survives_threshold(await self.search_hybrid(query, products, limit=limit))


@runtime_checkable
class BM25Gateway(Protocol):
    """Gateway boundary for the sparse-only retriever (open contract + BM25)."""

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


class WeaviateBM25Retriever(_WeaviateRetriever):
    """Sparse-only (BM25F) retriever over the canonical Weaviate collection."""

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
        super().__init__(
            config=config,
            retrieval_limit=retrieval_limit,
            candidate_depth=candidate_depth,
            rrf_k=rrf_k,
            original_query_weight=original_query_weight,
            rewritten_query_weight=rewritten_query_weight,
            query_properties=query_properties,
            planner=planner,
            gateway=gateway,
            expected_object_count=expected_object_count,
            schema=schema,
            retry=retry,
        )
        self._failure_message = "weaviate bm25 retrieval failed"

    async def search_bm25(
        self,
        query: str,
        products: tuple[Product, ...],
        *,
        limit: int | None = None,
    ) -> tuple[HybridHit, ...]:
        """One BM25F search over the original query with score diagnostics."""
        if not products:
            return ()
        gateway = self._gateway
        if not isinstance(gateway, BM25Gateway):
            raise WeaviateUnavailableError("no gateway configured for the retriever")

        async def _search() -> tuple[GatewayHit, ...]:
            # The SDK call is blocking, so it runs in a worker thread: the
            # event loop stays free and the request budget can enforce its
            # deadline even when Weaviate hangs instead of failing fast.
            return await asyncio.to_thread(
                gateway.bm25_search,
                query=query,
                limit=limit if limit is not None else self._candidate_depth,
                products=products,
                query_properties=self._query_properties,
            )

        hits = await self._search_with_retry(_search)
        return tuple(_hit_from_gateway(hit, rank) for rank, hit in enumerate(hits, start=1))

    async def _ranked_hits(
        self, query: str, products: tuple[Product, ...], limit: int | None
    ) -> tuple[HybridHit, ...]:
        return await self.search_bm25(query, products, limit=limit)
