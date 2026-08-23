"""Application composition and explicit resource lifecycle.

:class:`ApplicationRuntime` is the composition root: it builds the immutable
application graph once, creates an adapter-owned generator (which owns its
provider client) when configured, and closes only the resources it created.
A caller-supplied generator is borrowed and never closed here. No import-time
network or provider I/O happens anywhere in this module, and the provider SDK
is never imported at module load: the OpenAI adapter is imported lazily inside
:func:`create_owned_generator`, which runs only in the ``GENERATOR=openai``
configuration branch with the optional ``generation-openai`` group installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    LocalBM25Retriever,
    PlannedBM25Retriever,
    load_local_corpus,
)
from healthcare_rag.application.ports import AnswerGenerator, Retriever
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings

if TYPE_CHECKING:
    # Annotation-only reference: never executed, so importing this module
    # never touches the optional ``generation-openai`` SDK.
    from healthcare_rag.adapters.generation.openai import OwnedOpenAIGenerator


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
        self._service: RagApplicationService | None = None
        self._closed = False

    @property
    def service(self) -> RagApplicationService:
        """The started application; raises if the runtime has not started."""
        if self._closed or self._service is None:
            raise RuntimeError("ApplicationRuntime has not been started")
        return self._service

    async def start(self) -> None:
        """Build the immutable application graph; idempotent.

        Configuration errors (missing API key, unknown generator, unsupported
        profile) raise :class:`ValueError` here, before any generator is
        created. The retriever is composed through the retrieval profile seam
        (:meth:`healthcare_rag.settings.Settings.build_retrieval_profile`):
        the default ``lexical-baseline-v1`` profile reproduces the accepted
        planned-BM25 runtime exactly.
        """
        if self._closed:
            raise RuntimeError("ApplicationRuntime has been closed")
        if self._service is not None:
            return
        try:
            settings = self._settings
            profile = settings.build_retrieval_profile()
            # Build the immutable canonical corpus index exactly once at
            # startup; the request path performs no file reads or index work.
            index = load_local_corpus(settings.data_dir, settings.docs_dir)
            retriever: Retriever
            if profile.kind == "weaviate-hybrid-reranked-v1":
                # Unreachable through Settings validation (no adapter exists
                # yet); kept exhaustive so the seam fails closed if bypassed.
                raise ValueError(
                    "retrieval profile 'weaviate-hybrid-reranked-v1' is not "
                    "implemented: no Weaviate adapter exists yet"
                )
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
            self._service = RagApplicationService(SafetyPolicy(), retriever, generator)
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Idempotently close resources this runtime created.

        Borrowed generators are never closed; the adapter-owned generator is
        closed exactly once even if ``close`` is called repeatedly.
        """
        if self._closed:
            return
        self._closed = True
        owned = self._owned_generator
        self._owned_generator = None
        self._service = None
        if owned is not None:
            await owned.close()

    async def __aenter__(self) -> ApplicationRuntime:
        try:
            await self.start()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()
