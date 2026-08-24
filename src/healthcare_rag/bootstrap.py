"""Application composition and explicit resource lifecycle.

:class:`ApplicationRuntime` is the composition root: it builds the immutable
application graph once, creates an adapter-owned generator (which owns its
provider client) when configured, and closes only the resources it created.
A caller-supplied generator is borrowed and never closed here. No import-time
network or provider I/O happens anywhere in this module, and the provider SDK
is never imported at module load: the OpenAI adapter is imported lazily inside
:func:`create_owned_generator`, which runs only in the ``GENERATOR=openai``
configuration branch with the optional ``generation-openai`` group installed,
and the Weaviate adapter is imported lazily inside
:func:`build_weaviate_retriever`, which runs only when the primary
``weaviate-hybrid-v1`` profile is selected.

Semantic safety: when ``SEMANTIC_SAFETY_ENABLED`` is set, the runtime builds
the composite policy (deterministic first, semantic stage only on a
deterministic answer, downward-only) via
:func:`healthcare_rag.adapters.safety.composite.build_semantic_safety`; the
flag has a real runtime effect — the deterministic-only :class:`SafetyPolicy`
is never used when it is enabled.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.degradation import (
    DegradationConfig,
    RetryBudget,
    load_degradation_config,
)
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    LocalBM25Retriever,
    PlannedBM25Retriever,
    load_local_corpus,
)
from healthcare_rag.adapters.safety.composite import build_semantic_safety
from healthcare_rag.application.ports import AnswerGenerator, PolicyEvaluator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.ingestion.weaviate_index import (
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateGateway,
    WeaviateSchemaError,
)
from healthcare_rag.retrieval.profiles import WeaviateHybridProfileV1
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings

if TYPE_CHECKING:
    # Annotation-only references: never executed, so importing this module
    # never touches the optional ``generation-openai`` SDK or the Weaviate
    # adapter (the single home of the Weaviate SDK import).
    from healthcare_rag.adapters.generation.openai import OwnedOpenAIGenerator
    from healthcare_rag.adapters.retrieval.weaviate import WeaviateHybridRetriever


def create_owned_generator(api_key: str, model: str) -> OwnedOpenAIGenerator:
    """Create an adapter-owned OpenAI generator, importing the adapter lazily.

    The default install has no ``openai`` SDK: the adapter module is imported
    only when this factory is actually called (``GENERATOR=openai`` with the
    ``generation-openai`` group installed). Keeping the name module-level lets
    tests patch the composition-root factory without importing the SDK.

    Selecting OpenAI without the optional SDK installed is a configuration
    error, not an unexpected defect: the missing ``openai`` module is
    translated to a :class:`ValueError` naming the ``generation-openai``
    dependency group so the CLI reports an actionable configuration message.
    Any other missing module is an unexpected defect and propagates.
    """
    try:
        from healthcare_rag.adapters.generation.openai import (
            create_owned_generator as _create_owned_generator,
        )
    except ModuleNotFoundError as error:
        if error.name is not None and error.name.split(".", 1)[0] == "openai":
            raise ValueError(
                "GENERATOR=openai requires the optional 'generation-openai' "
                "dependency group; install it with "
                "`uv sync --locked --group generation-openai`"
            ) from error
        raise
    return _create_owned_generator(api_key, model)


async def build_weaviate_retriever(
    settings: Settings,
    profile: WeaviateHybridProfileV1,
    *,
    limit: int,
    corpus_fingerprint: str,
    document_count: int,
    gateway: WeaviateGateway | None = None,
    embedder: TEIEmbedder | None = None,
    schema: MonographEvidenceSchema | None = None,
    retry: RetryBudget | None = None,
) -> WeaviateHybridRetriever:
    """Build and open the primary Weaviate hybrid retriever (fail closed).

    The adapter module (the single home of the Weaviate SDK import) is
    imported lazily so the lexical runtime never touches the SDK. The
    expected object count comes from the pinned index manifest when one is
    configured (with a corpus-fingerprint cross-check against the loaded
    corpus), otherwise from the canonical corpus record count — either way a
    stale or mismatched live collection fails :meth:`open` with a typed
    error before any query. The retriever is closed on any open failure so
    the composition root never leaks a half-opened gateway.
    """
    from healthcare_rag.adapters.retrieval.weaviate import (
        WeaviateHybridRetriever,
        build_gateway,
    )

    config = settings.build_weaviate_index_config()
    manifest = settings.weaviate_manifest()
    expected: int | None
    if manifest is not None:
        if manifest.corpus_fingerprint != corpus_fingerprint:
            raise WeaviateSchemaError(
                "weaviate index manifest corpus fingerprint disagrees with the loaded corpus"
            )
        expected = manifest.object_count
    else:
        expected = document_count
    retriever = WeaviateHybridRetriever(
        config=config,
        alpha=profile.hybrid_alpha,
        retrieval_limit=limit,
        candidate_depth=profile.candidate_depth,
        rrf_k=profile.rrf_k,
        original_query_weight=profile.original_query_weight,
        rewritten_query_weight=profile.rewritten_query_weight,
        vector_threshold=profile.vector_threshold,
        query_properties=profile.bm25f_properties,
        planner=DeterministicQueryPlanner(route=route_products),
        gateway=gateway if gateway is not None else build_gateway(config),
        embedder=embedder,
        schema=schema,
        expected_object_count=expected,
        retry=retry,
    )
    try:
        await asyncio.to_thread(retriever.open)
    except BaseException:
        retriever.close()
        raise
    return retriever


class ApplicationRuntime:
    """Own the application graph and close only generators this runtime created.

    Usage::

        async with ApplicationRuntime(settings) as runtime:
            outcome = await runtime.service.answer(request)

    Startup and close are idempotent: starting twice is a no-op and closing
    twice closes the owned generator exactly once. A generator passed by the
    caller is borrowed, never closed.
    """

    def __init__(self, settings: Settings, generator: AnswerGenerator | None = None) -> None:
        self._settings = settings
        self._borrowed_generator = generator
        self._owned_generator: OwnedOpenAIGenerator | None = None
        self._owned_retriever: WeaviateHybridRetriever | None = None
        self._service: RagApplicationService | None = None
        self._degradation: DegradationConfig | None = None
        self._closed = False

    @property
    def service(self) -> RagApplicationService:
        """The started application; raises if the runtime has not started."""
        if self._closed or self._service is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._service

    @property
    def degradation(self) -> DegradationConfig:
        """The validated degradation configuration (stage/total budgets).

        Available after :meth:`start`; raises before start or after close,
        exactly like :attr:`service`. Content-free by contract: budgets
        only, never queries or evidence.
        """
        if self._closed or self._degradation is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._degradation

    async def start(self) -> None:
        """Build the immutable application graph; idempotent.

        Configuration errors (missing API key, unknown generator, unsupported
        profile) raise :class:`ValueError` here, before any generator is
        created. The retriever is composed through the retrieval profile seam
        (:meth:`healthcare_rag.settings.Settings.build_retrieval_profile`):
        the default ``weaviate-hybrid-v1`` profile builds the fail-closed
        Weaviate hybrid retriever (the one shipped runtime); the
        ``lexical-baseline-v1`` profile remains a developer comparison
        path only — the application never switches to it automatically.
        When semantic safety is enabled, the policy is the composite
        (deterministic first, semantic stage only on a deterministic
        answer, downward-only).
        """
        if self._closed:
            raise RuntimeError("ApplicationRuntime has been closed")
        if self._service is not None:
            return
        try:
            settings = self._settings
            # The degradation configuration (stage + total time budgets and
            # the bounded retry budget) is validated once at startup; an
            # invalid config fails closed before any provider client is
            # created.
            degradation = load_degradation_config()
            self._degradation = degradation
            profile = settings.build_retrieval_profile()
            # Build the immutable canonical corpus index exactly once at
            # startup; the request path performs no file reads or index work.
            index = load_local_corpus(settings.data_dir, settings.docs_dir)
            # The generator decision (including provider configuration
            # validation) is made BEFORE the retriever opens: a configuration
            # error (unknown generator, missing API key, missing provider
            # SDK) must fail without any network I/O, so diagnostics and
            # tests stay meaningful even while the semantic stack is down or
            # drifted. On a later failure the owned generator is still
            # closed exactly once by :meth:`close`.
            generator: AnswerGenerator
            if self._borrowed_generator is not None and settings.generator == "openai":
                # Borrowed generator overrides construction; its client
                # remains caller-owned and is never closed here.
                generator = self._borrowed_generator
            else:
                generator_config = settings.build_generator_config()
                if generator_config.kind == "openai":
                    owned = create_owned_generator(generator_config.api_key, generator_config.model)
                    self._owned_generator = owned
                    generator = owned.generator
                else:
                    if self._borrowed_generator is not None:
                        raise ValueError(
                            "a borrowed generator is only supported when GENERATOR=openai"
                        )
                    generator = ExtractiveAnswerGenerator()
            retriever: Retriever
            if isinstance(profile, WeaviateHybridProfileV1):
                owned_retriever = await build_weaviate_retriever(
                    settings,
                    profile,
                    limit=profile.retrieval_limit,
                    corpus_fingerprint=index.corpus_fingerprint,
                    document_count=len(index.documents),
                    retry=degradation.retry,
                )
                self._owned_retriever = owned_retriever
                retriever = owned_retriever
            elif profile.kind == "lexical-baseline-v1":
                if profile.query_planning_mode == "none":
                    # Kill switch: the original-only retriever, exactly as before.
                    retriever = LocalBM25Retriever(index, limit=profile.retrieval_limit)
                else:
                    retriever = PlannedBM25Retriever(
                        index,
                        limit=profile.retrieval_limit,
                        candidate_depth=profile.query_planning_candidate_depth,
                        mode=profile.query_planning_mode,
                        variant_weight=profile.query_planning_variant_weight,
                        rrf_k=profile.query_planning_rrf_k,
                        planner=DeterministicQueryPlanner(route=route_products),
                    )
            else:
                # Unreachable through Settings validation (closed profile
                # vocabulary); kept exhaustive so the seam fails closed if
                # bypassed.
                raise ValueError(f"retrieval profile {profile.kind!r} is not implemented")
            policy: PolicyEvaluator
            if settings.semantic_safety_enabled:
                safety_config = settings.build_safety_config()
                if safety_config.mode != "semantic-enhanced":
                    raise ValueError("semantic safety requires the semantic-enhanced configuration")
                policy = build_semantic_safety(
                    safety_config, examples_path=settings.safety_examples()
                )
            else:
                policy = SafetyPolicy()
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

    async def close(self) -> None:
        """Idempotently close resources this runtime created.

        Borrowed generators are never closed; the adapter-owned generator and
        the adapter-owned Weaviate retriever are each closed exactly once
        even if ``close`` is called repeatedly.
        """
        if self._closed:
            return
        self._closed = True
        owned = self._owned_generator
        self._owned_generator = None
        owned_retriever = self._owned_retriever
        self._owned_retriever = None
        self._service = None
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
