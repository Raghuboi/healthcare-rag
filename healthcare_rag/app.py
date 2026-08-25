"""Composition root: probe once, resolve the immutable capability plan,
build one runtime graph, own lifecycle.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pydantic import SecretStr

from healthcare_rag.application.errors import CorpusUnavailableError, RetrievalUnavailableError
from healthcare_rag.application.ports import AnswerGenerator, PolicyEvaluator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.config import (
    CapabilityPlan,
    CapabilityProbe,
    DegradationConfig,
    Settings,
    load_degradation_config,
    resolve_capability_plan,
    validate_timeout_ladder,
)
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.models import UserRequest
from healthcare_rag.domain.outcomes import AssistantOutcome
from healthcare_rag.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.generation.openai_compatible import create_owned_generator
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity, RerankerModelIdentity
from healthcare_rag.retrieval.embedding import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    TEIEmbedder,
)
from healthcare_rag.retrieval.indexing import (
    GatewayHit,
    ManifestMismatchError,
    MonographEvidenceSchema,
    WeaviateGateway,
    WeaviateIndexError,
    WeaviateSchemaError,
    load_corpus,
)
from healthcare_rag.retrieval.ranking import (
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    FlashRankReranker,
    HttpRerankClient,
    RerankStage,
    flashrank_ready,
    verify_reranker_identity,
)
from healthcare_rag.retrieval.retry import RetryBudget
from healthcare_rag.retrieval.rewriting import ORIGINAL_WEIGHT, DeterministicQueryPlanner
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products

if TYPE_CHECKING:
    # Annotation-only: never executed, so importing this module never touches
    # the Weaviate SDK (the single home of the Weaviate SDK import).
    from healthcare_rag.generation.openai_compatible import OwnedOpenAIGenerator
    from healthcare_rag.retrieval.weaviate import WeaviateHybridRetriever


class AnswerService(Protocol):
    """The single application entry both transports call."""

    async def answer(self, request: UserRequest) -> AssistantOutcome: ...


class RuntimeLike(Protocol):
    """The minimal runtime surface both transports need."""

    @property
    def service(self) -> AnswerService: ...

    @property
    def capability_plan(self) -> CapabilityPlan: ...

    async def health_payload(self) -> dict[str, object]: ...

    async def start(self) -> None: ...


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
        raise RetrievalUnavailableError("weaviate is unreachable")

    def close(self) -> None:
        return None


async def probe_capabilities(
    settings: Settings,
    corpus_fingerprint: str,
    corpus_object_count: int,
    *,
    generation_key: SecretStr | None,
) -> _StartupProbe:
    """Probe every configured capability once (bounded, fail-soft)."""
    from healthcare_rag.retrieval.weaviate import build_gateway

    embedding_healthy = False
    embedding_identity: EmbeddingModelIdentity | None = None
    if settings.embedding_base_url is not None:
        embedder = TEIEmbedder(
            settings.embedding_base_url,
            max_retries=0,
            timeout=min(settings.weaviate_timeout_seconds, 2.0),
        )
        try:
            info = await asyncio.to_thread(embedder.info)
            vector = (await asyncio.to_thread(embedder.embed, ("startup probe",)))[0]
            embedding_identity = EmbeddingModelIdentity(
                model_id=EMBEDDING_MODEL_ID,
                model_revision=EMBEDDING_MODEL_REVISION,
                dimension=EMBEDDING_DIMENSION,
                normalize_embeddings=True,
            )
            # The reference path requires the LIVE identity to match the
            # pinned model id, immutable revision, and expected dimension;
            # auto visibly degrades to BM25 on any mismatch.
            embedding_healthy = (
                info.get("model_id") == settings.embedding_reported_model_id
                and info.get("model_sha") == EMBEDDING_MODEL_REVISION
                and len(vector) == EMBEDDING_DIMENSION
            )
        except WeaviateIndexError:
            embedding_healthy = False
    try:
        manifest = settings.weaviate_manifest()
    except ManifestMismatchError:
        manifest = None
    # The live embedding identity must agree with the hybrid manifest's
    # pinned identity when a hybrid manifest exists (reference fails closed;
    # auto degrades).
    if (
        embedding_healthy
        and embedding_identity is not None
        and manifest is not None
        and manifest.mode == "hybrid"
        and manifest.embedding is not None
    ):
        embedding_healthy = embedding_identity == manifest.embedding.identity
    manifest_matches = (
        manifest is not None
        and manifest.mode == "hybrid"
        and manifest.corpus_fingerprint == corpus_fingerprint
    )
    expected = (
        manifest.object_count
        if manifest is not None and manifest.corpus_fingerprint == corpus_fingerprint
        else corpus_object_count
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
            # Liveness AND pinned identity: the external reranker must serve
            # the pinned model at the pinned revision, not just answer.
            await asyncio.to_thread(
                verify_reranker_identity,
                client,
                RERANKER_MODEL_ID,
                RERANKER_MODEL_REVISION,
            )
            external_healthy = True
        except RetrievalUnavailableError:
            external_healthy = False
    return _StartupProbe(
        capabilities=CapabilityProbe(
            embedding_healthy=embedding_healthy,
            index_compatible=sparse_ready and manifest_matches,
            external_reranker_configured=external_configured,
            external_reranker_healthy=external_healthy,
            local_reranker_available=flashrank_ready(
                settings.flashrank_model, settings.flashrank_cache_dir
            ),
            provider_generation_configured=generation_key is not None,
            embedding_identity=embedding_identity,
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
    """Build the Weaviate retriever for the resolved plan."""
    from healthcare_rag.retrieval.weaviate import (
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
    """Composition root: probe once, resolve the plan, own created resources."""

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

    async def health_payload(self) -> dict[str, object]:
        """Report current checks against this runtime's immutable startup plan."""
        from healthcare_rag.diagnostics import build_health_payload_async

        payload = await build_health_payload_async(
            self._settings,
            selected_plan=self.capability_plan,
        )
        return payload.model_dump(mode="json")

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
            # Enforce the strict ladder (single authority, shared with diagnostics).
            validate_timeout_ladder(settings, degradation)
            try:
                corpus_manifest, records = load_corpus(settings.data_dir, settings.docs_dir)
            except ManifestMismatchError as error:
                raise CorpusUnavailableError(
                    "local corpus is missing, stale, or invalid"
                ) from error
            probe = await probe_capabilities(
                settings,
                corpus_manifest.corpus_fingerprint,
                len(records),
                generation_key=settings.generation_api_key,
            )
            try:
                plan = resolve_capability_plan(probe.capabilities, mode=settings.app_mode)
                self._capability_plan = plan
                retriever = await self._build_retriever(
                    plan,
                    probe,
                    settings,
                    corpus_manifest.corpus_fingerprint,
                    degradation,
                )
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
            key.get_secret_value(),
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
        corpus_fingerprint: str,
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
                corpus_fingerprint=corpus_fingerprint,
                gateway=probe.gateway,
                retry=degradation.retry,
                # Auto's probe already verified the open contract; reference
                # re-verifies fail-closed so nothing changed between probe and serve.
                open_retriever=plan.mode == "reference",
            )
        else:
            from healthcare_rag.retrieval.weaviate import WeaviateBM25Retriever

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
            rerank_depth=settings.rerank_depth,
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
