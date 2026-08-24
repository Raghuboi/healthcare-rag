"""Composition root: probe capabilities once, resolve the auto/reference plan.

:class:`ApplicationRuntime` probes every capability ONCE at startup, resolves
the immutable plan (:mod:`healthcare_rag.retrieval.capabilities`), builds the
plan's graph, and closes only resources it created (borrowed generators are
never closed). ``auto`` (default) always starts, degrading hybrid -> Weaviate
BM25, external reranker -> local FlashRank -> none, provider generation ->
extractive; a Weaviate outage still starts with a typed fail-closed retriever
so urgent/refused requests work with zero dependency calls. ``reference``
requires hybrid retrieval, a learned reranker, provider generation, and a
compatible index and raises :class:`CapabilityResolutionError` before
serving. Requests never switch modes or backends; the deterministic safety
policy is the only policy.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.generation.openai import create_owned_generator
from healthcare_rag.adapters.retrieval.degradation import (
    DegradationConfig,
    RetryBudget,
    load_degradation_config,
)
from healthcare_rag.adapters.retrieval.flashrank import FlashRankReranker, flashrank_available
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    load_local_corpus,
)
from healthcare_rag.adapters.retrieval.reranker_client import HttpRerankClient
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.application.ports import AnswerGenerator, PolicyEvaluator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    GatewayHit,
    ManifestMismatchError,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateGateway,
    WeaviateIndexError,
    WeaviateSchemaError,
)
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity, RerankerModelIdentity
from healthcare_rag.retrieval.capabilities import (
    CapabilityPlan,
    CapabilityProbe,
    resolve_capability_plan,
)
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.query_planning import ORIGINAL_WEIGHT
from healthcare_rag.retrieval.reranking import (
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    RerankStage,
)
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings

if TYPE_CHECKING:
    # Annotation-only: never executed, so importing this module never touches
    # the Weaviate adapter (the single home of the Weaviate SDK import).
    from healthcare_rag.adapters.generation.openai import OwnedOpenAIGenerator
    from healthcare_rag.adapters.retrieval.weaviate import (
        WeaviateHybridRetriever,
    )


class ProbedGateway(WeaviateGateway, Protocol):
    """The Weaviate contract plus sparse BM25: one probed gateway, both retrievers."""

    def bm25_search(
        self,
        *,
        query: str,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]: ...


class ClosableRetriever(Retriever, Protocol):
    """Retriever resources owned by the runtime expose idempotent close."""

    def close(self) -> None: ...


@dataclass(frozen=True)
class _StartupProbe:
    """One fail-soft startup probe: capabilities, the gateway, expected count."""

    capabilities: CapabilityProbe
    gateway: ProbedGateway | None
    expected_object_count: int | None


class _UnavailableRetriever:
    """Typed request-time outage used when auto starts without Weaviate."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        raise RetrievalUnavailable("weaviate is unreachable")

    def close(self) -> None:
        return None


async def probe_capabilities(
    settings: Settings,
    index: LocalCorpusIndex,
    *,
    generation_key: str | None,
) -> _StartupProbe:
    """Probe embedding health, the Weaviate contract, rerankers, generation (fail-soft).

    The connected gateway is returned for reuse so the retriever never
    connects twice; ``auto`` degrades on any failure, ``reference`` fails closed.
    """
    from healthcare_rag.adapters.retrieval.weaviate import build_gateway

    embedding_healthy = False
    if settings.embedding_base_url is not None:
        embedder = TEIEmbedder(
            settings.embedding_base_url,
            max_retries=0,
            timeout=min(settings.weaviate_timeout_seconds, 2.0),
        )
        try:
            embedding_info = await asyncio.to_thread(embedder.info)
            embedding_healthy = (
                embedding_info.get("model_id") == settings.embedding_reported_model_id
            )
        except WeaviateIndexError:
            embedding_healthy = False
    try:
        manifest = settings.weaviate_manifest()
    except ManifestMismatchError:
        manifest = None
    manifest_matches = (
        manifest is not None
        and manifest.mode == "hybrid"
        and manifest.corpus_fingerprint == index.corpus_fingerprint
    )
    expected = (
        manifest.object_count
        if manifest is not None and manifest.corpus_fingerprint == index.corpus_fingerprint
        else len(index.documents)
    )
    try:
        gateway = await asyncio.to_thread(build_gateway, settings.build_weaviate_index_config())
    except Exception:
        gateway = None
    sparse_ready = False
    if gateway is not None:
        try:
            config = settings.build_weaviate_index_config()
            sparse_ready = (
                gateway.is_ready()
                and gateway.collection_exists(config.collection)
                and MonographEvidenceSchema().matches_server(
                    gateway.collection_config(config.collection)
                )
                and gateway.count_objects() == expected
            )
        except Exception:
            gateway.close()
            gateway = None
    if gateway is not None and not sparse_ready:
        await asyncio.to_thread(gateway.close)
        gateway = None
    external_configured = settings.reranker_base_url is not None
    external_healthy = False
    if external_configured:
        client = HttpRerankClient(
            settings.reranker_base_url or "",
            timeout=settings.reranker_timeout_seconds,
            max_retries=0,
        )
        try:
            await asyncio.to_thread(client.health)
        except RetrievalUnavailable:
            external_healthy = False
        else:
            external_healthy = True
    return _StartupProbe(
        capabilities=CapabilityProbe(
            embedding_healthy=embedding_healthy,
            index_compatible=sparse_ready and manifest_matches,
            external_reranker_configured=external_configured,
            external_reranker_healthy=external_healthy,
            local_reranker_available=flashrank_available(),
            provider_generation_configured=generation_key is not None,
            embedding_identity=EmbeddingModelIdentity(
                model_id=EMBEDDING_MODEL_ID,
                model_revision=EMBEDDING_MODEL_REVISION,
                dimension=EMBEDDING_DIMENSION,
                normalize_embeddings=True,
            ),
            reranker_identity=RerankerModelIdentity(
                model_id=RERANKER_MODEL_ID,
                model_revision=RERANKER_MODEL_REVISION,
            ),
            generation_model=settings.generation_model,
        ),
        gateway=gateway,
        expected_object_count=expected if sparse_ready else None,
    )


async def build_weaviate_retriever(
    settings: Settings,
    *,
    limit: int,
    corpus_fingerprint: str,
    gateway: WeaviateGateway | None = None,
    embedder: TEIEmbedder | None = None,
    schema: MonographEvidenceSchema | None = None,
    retry: RetryBudget | None = None,
    open_retriever: bool = True,
) -> WeaviateHybridRetriever:
    """Build the hybrid retriever; ``open_retriever`` (reference) fails closed on drift.

    The auto plan skips the open because its startup probe already verified
    the same contract.
    """
    from healthcare_rag.adapters.retrieval.weaviate import (
        WeaviateHybridRetriever,
        build_gateway,
    )

    config = settings.build_weaviate_index_config()
    manifest = settings.weaviate_manifest()
    if manifest is None or manifest.mode != "hybrid":
        raise WeaviateSchemaError("hybrid retrieval requires a pinned hybrid index manifest")
    if manifest.corpus_fingerprint != corpus_fingerprint:
        raise WeaviateSchemaError(
            "weaviate index manifest corpus fingerprint disagrees with the loaded corpus"
        )
    expected = manifest.object_count
    retriever = WeaviateHybridRetriever(
        config=config,
        alpha=settings.hybrid_alpha,
        retrieval_limit=limit,
        candidate_depth=settings.hybrid_candidate_depth,
        rrf_k=settings.hybrid_rrf_k,
        original_query_weight=ORIGINAL_WEIGHT,
        rewritten_query_weight=settings.hybrid_variant_weight,
        vector_threshold=settings.hybrid_vector_threshold,
        query_properties=settings.bm25f_properties,
        planner=DeterministicQueryPlanner(route=route_products),
        gateway=gateway if gateway is not None else build_gateway(config),
        embedder=embedder,
        schema=schema,
        expected_object_count=expected,
        retry=retry,
    )
    if not open_retriever:
        return retriever
    try:
        await asyncio.to_thread(retriever.open)
    except BaseException:
        retriever.close()
        raise
    return retriever


class ApplicationRuntime:
    """Composition root: probe once, resolve the plan, own created resources.

    ``async with ApplicationRuntime(settings) as runtime:`` then
    ``runtime.capability_plan`` / ``runtime.service.answer(request)``.
    Startup/close are idempotent; borrowed generators are never closed.
    """

    def __init__(self, settings: Settings, generator: AnswerGenerator | None = None) -> None:
        self._settings = settings
        self._borrowed_generator = generator
        self._owned_generator: OwnedOpenAIGenerator | None = None
        self._owned_retriever: ClosableRetriever | None = None
        self._service: RagApplicationService | None = None
        self._degradation: DegradationConfig | None = None
        self._capability_plan: CapabilityPlan | None = None
        self._closed = False

    @property
    def service(self) -> RagApplicationService:
        """The started application; raises before start or after close."""
        if self._closed or self._service is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._service

    @property
    def degradation(self) -> DegradationConfig:
        """The validated degradation configuration (stage/total budgets)."""
        if self._closed or self._degradation is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._degradation

    @property
    def capability_plan(self) -> CapabilityPlan:
        """The startup-resolved immutable plan every request follows."""
        if self._closed or self._capability_plan is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._capability_plan

    async def start(self) -> None:
        """Probe once, resolve the plan, build the graph (idempotent)."""
        if self._closed:
            raise RuntimeError("ApplicationRuntime has been closed")
        if self._service is not None:
            return
        try:
            settings = self._settings
            degradation = load_degradation_config()
            self._degradation = degradation
            # Enforce the strict ladder: SDK timeout < stage budget < request total.
            if not (
                settings.reranker_timeout_seconds
                < degradation.retrieval_budget_seconds
                < degradation.request_budget_seconds
            ):
                raise ValueError(
                    "timeout ladder violation: RERANKER_TIMEOUT_SECONDS must be below the "
                    "retrieval stage budget, which must be below the request total"
                )
            if not (
                settings.generation_timeout_seconds
                < degradation.generation_budget_seconds
                < degradation.request_budget_seconds
            ):
                raise ValueError(
                    "timeout ladder violation: GENERATION_TIMEOUT_SECONDS must be below the "
                    "generation stage budget, which must be below the request total"
                )
            # Build the immutable canonical corpus index exactly once at startup.
            index = load_local_corpus(settings.data_dir, settings.docs_dir)
            probe = await probe_capabilities(
                settings, index, generation_key=settings.generation_api_key
            )
            try:
                plan = resolve_capability_plan(probe.capabilities, mode=settings.app_mode)
                self._capability_plan = plan
                retriever = await self._build_retriever(plan, probe, settings, index, degradation)
            except BaseException:
                if probe.gateway is not None:
                    await asyncio.to_thread(probe.gateway.close)
                raise
            # Register the retriever before the generator/service so a later
            # failure cannot leak a half-opened retriever or stage.
            self._owned_retriever = retriever
            generator = self._build_generator(plan, settings)
            policy: PolicyEvaluator = SafetyPolicy()
            self._service = RagApplicationService(
                policy,
                retriever,
                generator,
                request_budget_seconds=degradation.request_budget_seconds,
                policy_budget_seconds=degradation.policy_budget_seconds,
                retrieval_budget_seconds=degradation.retrieval_budget_seconds,
                generation_budget_seconds=degradation.generation_budget_seconds,
            )
        except BaseException:
            await self.close()
            raise

    def _build_generator(self, plan: CapabilityPlan, settings: Settings) -> AnswerGenerator:
        """The plan-selected generator; borrowed overrides provider."""
        if plan.generation != "provider":
            if self._borrowed_generator is not None:
                raise ValueError(
                    "a borrowed generator is only supported when provider generation is selected"
                )
            return ExtractiveAnswerGenerator()
        if self._borrowed_generator is not None:
            return self._borrowed_generator  # caller-owned, never closed here
        key = settings.generation_api_key
        if key is None:
            raise ValueError("provider generation requires GENERATION_API_KEY")
        owned = create_owned_generator(
            key,
            settings.generation_model,
            base_url=settings.generation_base_url,
            timeout=settings.generation_timeout_seconds,
        )
        self._owned_generator = owned
        return owned.generator

    async def _build_retriever(
        self,
        plan: CapabilityPlan,
        probe: _StartupProbe,
        settings: Settings,
        index: LocalCorpusIndex,
        degradation: DegradationConfig,
    ) -> ClosableRetriever:
        """The plan-selected retriever, wrapped with the rerank stage."""
        retriever: ClosableRetriever
        if plan.retrieval == "weaviate-hybrid":
            if probe.gateway is None:
                # Unreachable: hybrid requires a compatible index + probed gateway.
                raise RuntimeError("capability plan selected hybrid without a probed gateway")
            retriever = await build_weaviate_retriever(
                settings,
                limit=settings.retrieval_limit,
                corpus_fingerprint=index.corpus_fingerprint,
                gateway=probe.gateway,
                retry=degradation.retry,
                # Auto's probe already verified the open contract; reference
                # re-verifies fail-closed so nothing changed between probe and serve.
                open_retriever=plan.mode == "reference",
            )
        else:
            from healthcare_rag.adapters.retrieval.weaviate import WeaviateBM25Retriever

            if probe.gateway is None:
                retriever = _UnavailableRetriever()
            else:
                retriever = WeaviateBM25Retriever(
                    config=settings.build_weaviate_index_config(),
                    retrieval_limit=settings.retrieval_limit,
                    candidate_depth=settings.hybrid_candidate_depth,
                    rrf_k=settings.hybrid_rrf_k,
                    original_query_weight=ORIGINAL_WEIGHT,
                    rewritten_query_weight=settings.hybrid_variant_weight,
                    query_properties=settings.bm25f_properties,
                    planner=DeterministicQueryPlanner(route=route_products),
                    gateway=probe.gateway,
                    expected_object_count=probe.expected_object_count,
                    retry=degradation.retry,
                )
        client: HttpRerankClient | FlashRankReranker
        if plan.reranking == "external":
            client = HttpRerankClient(
                settings.reranker_base_url or "",
                timeout=settings.reranker_timeout_seconds,
                max_retries=0,
            )
        elif plan.reranking == "local":
            client = FlashRankReranker(
                model_name=settings.flashrank_model,
                cache_dir=settings.flashrank_cache_dir,
            )
            if plan.mode == "reference":
                # Reference requires the local reranker NOW: an eager model
                # load fails startup instead of the first request.
                await asyncio.to_thread(client.prepare)
        else:
            return retriever
        # A request-time reranker failure propagates as a typed retrieval
        # abstention (never a silent skip to the un-reranked list).
        return RerankStage(
            retriever,
            client,
            rerank_depth=settings.hybrid_candidate_depth,
            final_depth=settings.retrieval_limit,
            blend_weight=settings.rerank_blend_weight,
            max_per_section=settings.retrieval_limit,
            max_per_page=settings.retrieval_limit,
        )

    async def close(self) -> None:
        """Idempotently close only resources this runtime created."""
        if self._closed:
            return
        self._closed = True
        owned = self._owned_generator
        self._owned_generator = None
        owned_retriever = self._owned_retriever
        self._owned_retriever = None
        self._service = None
        self._capability_plan = None
        if owned is not None:
            await owned.close()
        if owned_retriever is not None:
            owned_retriever.close()

    async def __aenter__(self) -> ApplicationRuntime:
        try:
            await self.start()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()
