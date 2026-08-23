"""Read-only MCP inbound adapter exposing the final outcome envelope.

The server is an inbound adapter over one :class:`ApplicationRuntime` (the
composition root owns the runtime; this module never constructs one). Every
tool returns the same stable versioned envelope
(:mod:`healthcare_rag.domain.outcome_envelope`) that ``--format json`` emits,
so Hermes and the CLI are two faces of the same authority.

Authority surface (deliberately minimal):

- ``ask_monograph(query, retrieval_profile?)`` — one final outcome envelope;
  the optional profile parameter is accepted for forward compatibility and
  fails closed for any profile the runtime cannot already serve.
- ``health()`` — service status and the boundary-observable build identity
  (application/schema versions, supported products, retrieval profile
  vocabulary and accepted fingerprints, Weaviate connectivity, model
  readiness). Composition-root-owned configuration is reported as not
  exposed rather than guessed.
- ``compare_retrieval_profiles(query, profile_ids?)`` — development/demo
  diagnostic only: retrieval evidence ranks and timings with NO medical
  answer, disabled when ``MCP_DISABLE_COMPARE_PROFILES=1``.

There are NO write tools, file/resource/prompt surfaces, sampling, memory,
index mutations, or arbitrary shell access: the server registers zero
resources and zero prompts, and every tool is a pure read through the
application service.

The diagnostic comparison builds a read-only planned-BM25 retriever from the
accepted profile contract (``LexicalBaselineProfileV1`` defaults) and the
packaged corpus. This mirrors the composition root's construction for the
ONLY implemented profile; it is deliberately policy-free and generation-free
(retrieval diagnostics only, exactly like the accepted eval retrieval
benchmarks), and it is the smallest honest probe available while
``healthcare_rag.settings`` remains off-limits to adapters.

Transports: ``healthcare-rag-mcp`` (see :mod:`healthcare_rag.cli.mcp`) serves
stdio for local development and streamable HTTP for the Docker demo.
"""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol

from mcp.server import MCPServer

from healthcare_rag.domain.outcome_envelope import (
    SCHEMA_VERSION,
    serialize_outcome,
)
from healthcare_rag.domain.outcomes import AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.profiles import (
    PROFILE_IDS,
    LexicalBaselineProfileV1,
    ProfileId,
)
from healthcare_rag.retrieval.query_planning import planner_sha256

#: Set to ``1`` to remove the diagnostic comparison tool from the surface.
COMPARE_DISABLE_ENV = "MCP_DISABLE_COMPARE_PROFILES"

#: The accepted profile the runtime serves today; the only profile the
#: comparison diagnostic can probe.
_ACCEPTED_PROFILE_ID: ProfileId = "lexical-baseline-v1"

_SERVER_INSTRUCTIONS = (
    "Read-only monograph information assistant for the bundled Lipitor and "
    "metformin monographs. For any healthcare question, call ask_monograph and "
    "display the returned disposition, reason, message, and evidence exactly as "
    "returned. Never add diagnosis, dosage, or treatment advice. Never "
    "paraphrase urgent or refusal copy. Do not store queries in memory. Stop "
    "on tool errors."
)


class AnswerService(Protocol):
    """The single application entry the tools call.

    ``RagApplicationService`` satisfies this structurally; the adapter
    deliberately does not import the application service module (architecture
    contracts), so tests can substitute a fake.
    """

    async def answer(self, request: UserRequest) -> AssistantOutcome: ...


class RuntimeLike(Protocol):
    """The minimal runtime surface the tools need.

    :class:`healthcare_rag.bootstrap.ApplicationRuntime` satisfies this
    structurally; the adapter deliberately never imports the composition root
    or settings (architecture contracts), so tests can substitute a fake.
    """

    @property
    def service(self) -> AnswerService: ...

    async def start(self) -> None: ...


def _corpus_resource(kind: str) -> Path:
    """Resolve a runtime corpus resource from the installed package or checkout.

    Mirrors ``settings._corpus_path`` because ``healthcare_rag.settings`` is
    off-limits to adapters by architecture contract; this is path resolution
    only, never business logic.
    """
    packaged = resources.files("healthcare_rag").joinpath("corpus", kind)
    if packaged.is_file() or packaged.is_dir():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[4] / "corpus" / kind
    if checkout.exists():
        return checkout
    raise FileNotFoundError(f"runtime corpus resource not found for {kind!r}")


def _application_version() -> str:
    """Report the installed application version without failing the server."""
    try:
        return version("healthcare-rag")
    except PackageNotFoundError:
        return "unknown"


def _runtime_lifespan(
    runtime: RuntimeLike,
) -> Callable[[MCPServer], contextlib.AbstractAsyncContextManager[RuntimeLike]]:
    """One ApplicationRuntime per server session (borrowed, never closed here).

    The runtime is created and closed by the process entry point
    (:mod:`healthcare_rag.cli.mcp`) or by the test harness; ``start`` is
    idempotent, so entering the MCP lifespan is safe whether or not the owner
    already started it. The server never owns or closes the runtime.
    """

    @contextlib.asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[RuntimeLike]:
        await runtime.start()
        yield runtime

    return _lifespan


def _validate_profile_id(profile_id: str) -> None:
    """Fail closed on any profile the runtime cannot already serve."""
    if profile_id not in PROFILE_IDS:
        raise ValueError(
            f"unknown retrieval profile {profile_id!r}; known profiles: {', '.join(PROFILE_IDS)}"
        )
    if profile_id != _ACCEPTED_PROFILE_ID:
        raise ValueError(
            f"retrieval profile {profile_id!r} is not implemented; only "
            f"{_ACCEPTED_PROFILE_ID!r} is available"
        )


def create_mcp_server(
    runtime: RuntimeLike, *, enable_compare_profiles: bool | None = None
) -> MCPServer:
    """Build the read-only MCP tool surface over a caller-owned runtime.

    Args:
        runtime: the started (or startable) application runtime backing every
            tool; borrowed, never closed by the server.
        enable_compare_profiles: explicit override for the diagnostic
            comparison tool; when ``None`` the ``MCP_DISABLE_COMPARE_PROFILES``
            environment variable decides (any value other than ``1`` enables
            it), so the Docker demo can pin the surface in compose.
    """
    compare_enabled = (
        enable_compare_profiles
        if enable_compare_profiles is not None
        else os.environ.get(COMPARE_DISABLE_ENV) != "1"
    )
    server = MCPServer(
        "healthcare-rag",
        instructions=_SERVER_INSTRUCTIONS,
        lifespan=_runtime_lifespan(runtime),
    )

    @server.tool()
    async def ask_monograph(query: str, retrieval_profile: str | None = None) -> dict[str, object]:
        """Answer a question about the bundled Lipitor or metformin monographs.

        Returns the final outcome envelope: schema_version, disposition,
        reason, message, and evidence pointers (only for grounded answers).
        The optional retrieval_profile parameter is accepted for forward
        compatibility and fails closed unless it is the accepted default.
        """
        if retrieval_profile is not None:
            _validate_profile_id(retrieval_profile)
        request = UserRequest(query=query, correlation_id=f"mcp-{uuid.uuid4().hex[:12]}")
        outcome = await runtime.service.answer(request)
        return serialize_outcome(outcome).model_dump(mode="json")

    @server.tool()
    async def health() -> dict[str, object]:
        """Report service status and the boundary-observable build identity.

        Returns status, envelope schema version, application version,
        supported products, the retrieval profile vocabulary with accepted
        fingerprints, Weaviate connectivity, and model readiness.
        """
        profile = LexicalBaselineProfileV1()
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "application_version": _application_version(),
            "supported_products": [product.value for product in Product],
            "retrieval_profiles": {
                "vocabulary": list(PROFILE_IDS),
                "accepted_profile": _ACCEPTED_PROFILE_ID,
                "accepted_fingerprint": profile.fingerprint,
                "planner_fingerprint": planner_sha256(),
                "note": (
                    "profile selection is owned by the composition root; "
                    "only the accepted lexical baseline is implemented"
                ),
            },
            "weaviate": {
                "connected": False,
                "object_count": None,
                "note": "no Weaviate adapter exists in this build",
            },
            "model": {
                "status": "ready",
                "note": "the configured generator started successfully with the runtime",
            },
        }

    if compare_enabled:

        @server.tool()
        async def compare_retrieval_profiles(
            query: str, profile_ids: list[str] | None = None
        ) -> dict[str, object]:
            """Compare retrieval evidence ranks across profiles (diagnostic only).

            Development/demo diagnostic: returns per-profile evidence ranks,
            fingerprints, and timings with NO generated medical answer. Only
            the accepted lexical profile is implemented; the target semantic
            profile reports unavailable until its adapter lands.
            """
            if not query.strip():
                raise ValueError("query must not be empty")
            requested = profile_ids if profile_ids is not None else list(PROFILE_IDS)
            if not requested:
                raise ValueError("profile_ids must not be empty")
            unknown = sorted(set(requested) - set(PROFILE_IDS))
            if unknown:
                raise ValueError(
                    f"unknown retrieval profiles: {', '.join(unknown)}; "
                    f"known profiles: {', '.join(PROFILE_IDS)}"
                )
            results: dict[str, object] = {}
            for profile_id in requested:
                if profile_id == _ACCEPTED_PROFILE_ID:
                    results[profile_id] = await _probe_accepted_profile(query)
                else:
                    results[profile_id] = {
                        "status": "unavailable",
                        "reason": (
                            f"profile {profile_id!r} is not implemented: no adapter exists yet"
                        ),
                    }
            return {
                "diagnostic_only": True,
                "note": "retrieval diagnostics only; no medical answer is produced",
                "profiles": results,
            }

    return server


async def _probe_accepted_profile(query: str) -> dict[str, object]:
    """Run one policy-free, generation-free retrieval probe on the accepted profile.

    The probe builds the read-only planned-BM25 retriever from the accepted
    profile contract defaults and the packaged corpus, exactly as the eval
    retrieval benchmarks do; it never calls policy or generation and returns
    evidence ranks only (no evidence text, no medical answer).
    """
    from healthcare_rag.adapters.retrieval.local_bm25 import (
        PlannedBM25Retriever,
        load_local_corpus,
    )

    profile = LexicalBaselineProfileV1()
    index = load_local_corpus(_corpus_resource("chunks"), _corpus_resource("sources"))
    retriever = PlannedBM25Retriever(
        index,
        limit=profile.retrieval_limit,
        candidate_depth=profile.query_planning_candidate_depth,
        mode=profile.query_planning_mode,
        variant_weight=profile.query_planning_variant_weight,
        rrf_k=profile.query_planning_rrf_k,
    )
    started = time.monotonic()
    evidence = await retriever.retrieve(query, (Product.LIPITOR, Product.METFORMIN))
    elapsed_ms = round((time.monotonic() - started) * 1_000, 3)
    ranks = [
        {
            "rank": rank,
            "evidence_id": item.evidence_id,
            "product": item.product.value,
            "score": round(item.score, 6),
        }
        for rank, item in enumerate(evidence, start=1)
    ]
    return {
        "status": "ok",
        "profile": profile.kind,
        "fingerprint": profile.fingerprint,
        "mode": profile.query_planning_mode,
        "ranks": ranks,
        "timings_ms": {"retrieval": elapsed_ms},
    }
