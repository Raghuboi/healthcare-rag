"""Versioned, settings-driven health/diagnostic serialization for the CLI.

This module owns the machine contract behind ``healthcare-rag doctor``,
``healthcare-rag index status|reconcile``, ``healthcare-rag service
smoke``, and the ``GET /healthz`` endpoint of the OpenAI-compatible
transport (``healthcare-rag-http``). The payload is deliberately versioned
like the final outcome envelope (:mod:`healthcare_rag.domain.outcome_envelope`):
a string ``schema_version``, strict validation (unknown fields, wrong
types, and wrong versions are rejected), and an exhaustive field list that
carries metadata only — never raw queries, prompts, evidence text, provider
responses, secrets, or stack traces. The one bounded network touch is the
fail-soft semantic-stack readiness probe used when the semantic hybrid
profile is active (short timeouts, single retry, never raises): Weaviate
connectivity, collection schema identity, object count vs the corpus
manifest, the embedding service identity, and the reranker service
identity. Any probe failure degrades to a content-free ``false`` state so
diagnostics stay usable during an outage (fail closed, never raises).

The active retrieval profile is read from :class:`healthcare_rag.settings.Settings`
(the composition root's configuration authority) and never from a literal:
when the runtime default profile changes in Settings, ``doctor`` and
``index`` report the new profile automatically with no further edits here.
If Settings itself is invalid (for example a vocabulary profile with no
adapter yet), diagnostics fail closed with a content-free error instead of
silently falling back to a different profile.

Wire shape (``schema_version: "1.0"``):

- ``schema_version`` — this health contract's version, bumped only by a
  reviewed, cross-cutting wire change (mirrors the outcome envelope).
- ``profile`` — the active retrieval profile id selected by Settings.
- ``semantic_safety_enabled`` — whether the semantic safety stage is part
  of the runtime policy (Settings default true).
- ``prepared`` / ``corpus_present`` / ``corpus_fingerprint`` /
  ``evidence_count`` / ``product_chunk_counts`` — the legacy flat corpus
  contract consumed by the demo scripts and wheel smoke; kept byte-stable.
- ``profile_fingerprint`` — digest of every material setting of the active
  profile (from the profile contract, not recomputed here).
- ``profile_query_planning_mode`` — the active query-planning stage.
- ``profile_note`` — content-free context for the reported profile.
- ``index_fingerprint`` — the manifest's index-construction digest.
- ``service`` — name, application version, outcome-envelope version.
- ``products`` — per-product chunk counts and pinned source revisions
  (no text).
- ``index`` — the runtime index backend, its readiness, and the truthful
  live semantic-stack state for this build: Weaviate connectivity, schema
  identity, object count vs the corpus manifest, embedding-service
  identity, and reranker-service identity (all fail-soft probes).
- ``model`` — the generator kind and readiness without disclosing secrets.
- ``readiness`` — the derived stage checks (corpus, index, model). For the
  semantic profile the index stage requires the corpus AND the live
  semantic stack (Weaviate connected, canonical schema, counts match,
  embedding and reranker identities healthy); the lexical profile keeps
  the corpus-only contract (eval/benchmark path).

Every text field in this schema is a fixed, reviewed string; no field can
carry corpus or user content, so a parse of the payload is also a privacy
proof (see ``tests/contract/test_diagnostics_privacy.py``).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from pydantic import Field, TypeAdapter, field_validator

from healthcare_rag.adapters.retrieval.local_bm25 import load_local_corpus
from healthcare_rag.adapters.retrieval.weaviate import build_gateway, probe_http_health
from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.outcome_envelope import SCHEMA_VERSION as ENVELOPE_SCHEMA_VERSION
from healthcare_rag.domain.product_catalog import product_catalog
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion.manifest import ManifestError, load_manifest
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_MODEL_ID,
    TEIEmbedder,
    WeaviateIndexConfig,
    WeaviateIndexManager,
)
from healthcare_rag.retrieval.reranking import RERANKER_MODEL_ID, RERANKER_MODEL_REVISION
from healthcare_rag.settings import Settings

#: Public health-schema version; mirrors the outcome-envelope convention
#: (string ``"1.0"``) and is bumped only by a reviewed wire change.
HEALTH_SCHEMA_VERSION: Literal["1.0"] = "1.0"

#: Diagnostic backend label per implemented retrieval profile.
_BACKEND_BY_PROFILE: dict[str, str] = {
    "lexical-baseline-v1": "local-bm25",
    "weaviate-hybrid-reranked-v1": "weaviate-hybrid",
}

#: The canned, content-free end-to-end smoke probe. Never printed; the smoke
#: payload emits disposition and timing only.
_SMOKE_QUERY = "How should Lipitor be stored?"

#: Accepted embedding-service identities. The canonical pinned identity is
#: ``EMBEDDING_MODEL_ID``; the compose stack serves the derived ONNX export
#: from its read-only mount path (compose.yaml ``embedding-service``), so the
#: live ``/info`` reports the mount path. Both are pinned in this batch.
_EMBEDDING_IDENTITIES = (EMBEDDING_MODEL_ID, "/models/qwen3-embedding")

#: Reranker endpoint configuration channel. ``Settings`` has no reranker
#: field (the reranker is a service-level dependency of the semantic
#: profile), so the probe reads the same environment variable the compose
#: stack passes to the app container (``RERANKER_BASE_URL``).
_RERANKER_URL_ENV = "RERANKER_BASE_URL"
_DEFAULT_RERANKER_URL = "http://127.0.0.1:8002"

#: Bounded probe budget: short timeout and a single retry (the fail-soft
#: readiness pattern; diagnostics never block on a dead service). 5s covers
#: TEI answering /health + /info while its model backend is busy (measured
#: >2s under sustained embedding load); worst case is ~10s per service, and
#: probes never raise.
_PROBE_TIMEOUT_SECONDS = 5.0
_PROBE_MAX_RETRIES = 1


def _application_version() -> str:
    """Report the installed application version without failing diagnostics."""
    try:
        return version("healthcare-rag")
    except PackageNotFoundError:
        return "unknown"


def _corpus_present(settings: Settings) -> bool:
    """Every declared catalog resource plus the manifest must exist.

    The check is catalog-driven: each product entry declares its chunk file
    and source document, so adding a catalog product automatically extends
    the presence contract with no hardcoded file list here.
    """
    if not (settings.data_dir / "manifest.json").is_file():
        return False
    chunks_dir = settings.data_dir / "chunks"
    for entry in product_catalog():
        if not (chunks_dir / entry.chunk_filename).is_file():
            return False
        if not (settings.docs_dir / entry.source_filename).is_file():
            return False
    return True


class ServiceInfo(StrictModel):
    """Boundary-observable service identity and wire versions."""

    name: Literal["healthcare-rag"] = "healthcare-rag"
    application_version: str = Field(min_length=1)
    envelope_schema_version: str = Field(min_length=1)
    status: Literal["ok"] = "ok"


class ProductSourceInfo(StrictModel):
    """Per-product index metadata: counts and pinned source revisions only."""

    chunk_count: int = Field(ge=0)
    source_revision: str = Field(min_length=1, max_length=16)
    source_sha256: str = Field(min_length=64, max_length=64)


class WeaviateInfo(StrictModel):
    """Truthful live semantic-stack state: probed when the semantic profile is active.

    Every field is the outcome of a bounded, fail-soft probe: an unreachable
    service degrades to ``connected: false`` (or ``*_service: false``) with
    a content-free note, never an exception. ``schema_matches`` is the
    canonical-schema fingerprint equality (the live collection's minimal
    config hash vs :class:`MonographEvidenceSchema`); ``counts_match`` is
    the live object count vs the corpus manifest count; the embedding and
    reranker fields report service health AND pinned identity (the same
    pins the index manifest and compose stack use).
    """

    connected: bool = False
    object_count: int | None = None
    schema_matches: bool | None = None
    counts_match: bool | None = None
    embedding_service: bool = False
    embedding_model_id: str | None = None
    reranker_service: bool = False
    reranker_model_id: str | None = None
    note: str = "weaviate not active for the current profile"


class IndexInfo(StrictModel):
    """The runtime index backend and its readiness stage."""

    backend: str = Field(min_length=1, default="local-bm25")
    status: Literal["ready", "unprepared"]
    weaviate: WeaviateInfo = Field(default_factory=WeaviateInfo)


class ModelInfo(StrictModel):
    """Generator kind and readiness; never discloses keys or prompts."""

    kind: str = Field(min_length=1)
    status: Literal["ready", "configured", "unconfigured"]
    note: str = Field(min_length=1)


class ReadinessChecks(StrictModel):
    """The per-stage readiness verdicts behind the derived ``ready`` flag."""

    corpus: bool
    index: bool
    model: bool


class ReadinessInfo(StrictModel):
    """Derived, actionable readiness: every stage must pass."""

    ready: bool
    checks: ReadinessChecks


class DegradationInfo(StrictModel):
    """Explicit degradation state: active profile and degraded runtime stages.

    ``degraded_stages`` names only stages the ACTIVE runtime depends on
    that failed their bounded, fail-soft live probe: ``weaviate``,
    ``embedding``, and ``semantic_safety`` (the semantic classifier is
    hermetic unless an embedding service URL is configured, in which case
    that service failing degrades safety to the lowest authority — it never
    answers). The reranker service is not composed by the runtime and is
    therefore never reported here; ``make demo-ready`` covers its health.
    All values are content-free metadata.
    """

    profile: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    degraded_stages: tuple[str, ...] = ()
    note: str = Field(
        default=(
            "explicit degradation only: the runtime never switches profiles "
            "by itself; a degraded semantic stage abstains with a stable "
            "reason code and never answers"
        ),
        min_length=1,
    )

    @field_validator("degraded_stages", mode="before")
    @classmethod
    def _stages_from_json(cls, value: object) -> object:
        """Accept the JSON wire shape (list) while the model stays a tuple."""
        if isinstance(value, list):
            return tuple(value)
        return value


class HealthPayload(StrictModel):
    """The versioned, exhaustive health payload for doctor/index diagnostics.

    Flat legacy keys (``prepared``, ``corpus_present``, ``corpus_fingerprint``,
    ``evidence_count``, ``product_chunk_counts``) are kept byte-stable for the
    demo scripts and wheel smoke; every added key is metadata only.
    ``degradation`` is an additive, backward-compatible extension of the
    ``1.0`` wire contract: the field carries a default, so payloads produced
    before the extension still parse, and it reports profile + degraded
    stages with content-free notes only.
    """

    schema_version: Literal["1.0"] = HEALTH_SCHEMA_VERSION
    profile: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    semantic_safety_enabled: bool
    prepared: bool
    corpus_present: bool
    corpus_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    evidence_count: int = Field(ge=0)
    product_chunk_counts: dict[str, int]
    profile_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    profile_query_planning_mode: Literal["none", "section", "full"]
    profile_note: str = Field(min_length=1)
    index_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    service: ServiceInfo
    products: dict[str, ProductSourceInfo]
    index: IndexInfo
    model: ModelInfo
    readiness: ReadinessInfo
    degradation: DegradationInfo = Field(
        default_factory=lambda: DegradationInfo(profile="lexical-baseline-v1")
    )


class SmokePayload(StrictModel):
    """Content-free end-to-end probe result: disposition, reason, timing."""

    schema_version: Literal["1.0"] = HEALTH_SCHEMA_VERSION
    status: Literal["ok"] = "ok"
    disposition: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    elapsed_ms: float = Field(ge=0)
    note: str = Field(min_length=1)


HEALTH_ADAPTER: TypeAdapter[HealthPayload] = TypeAdapter(HealthPayload)
SMOKE_ADAPTER: TypeAdapter[SmokePayload] = TypeAdapter(SmokePayload)


def parse_health_payload(payload: object) -> HealthPayload:
    """Strictly validate an untrusted health payload.

    Raises :class:`pydantic.ValidationError` on any shape violation: unknown
    fields, wrong types, an invalid ``schema_version``, or metadata fields
    that fail their fixed patterns.
    """
    return HEALTH_ADAPTER.validate_python(payload)


def parse_smoke_payload(payload: object) -> SmokePayload:
    """Strictly validate an untrusted smoke payload (same guarantees)."""
    return SMOKE_ADAPTER.validate_python(payload)


def _model_info(settings: Settings) -> ModelInfo:
    """Derive the model stage from Settings without building any provider."""
    kind = settings.generator
    if kind == "extractive":
        return ModelInfo(
            kind="extractive",
            status="ready",
            note="deterministic extractive generator; no provider call",
        )
    if kind == "openai":
        if settings.openai_api_key:
            return ModelInfo(
                kind="openai",
                status="configured",
                note="openai generator configured; credentials are never reported",
            )
        return ModelInfo(
            kind="openai",
            status="unconfigured",
            note="GENERATOR=openai requires OPENAI_API_KEY",
        )
    return ModelInfo(
        kind=kind,
        status="unconfigured",
        note="GENERATOR must be 'extractive' or 'openai'",
    )


class RerankerProbe(StrictModel):
    """Bounded, fail-soft reranker-service probe result (identity + health).

    ``healthy`` requires both the TEI ``/health`` endpoint and the pinned
    model identity (``model_id`` + ``model_sha`` from ``/info``). The probe
    never raises: any failure degrades to ``healthy: false`` with a
    content-free note.
    """

    healthy: bool
    model_id: str | None = None
    note: str


def _bounded_get(url: str, timeout: float, max_retries: int) -> dict[str, object] | None:
    """One bounded GET returning parsed JSON, or ``None`` on any failure.

    Bounded probe helper for the semantic-stack diagnostics: short timeout,
    a single retry, and every failure (network, HTTP status, malformed
    JSON) degrades to ``None`` so diagnostics never raise.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
        ) as error:
            last_error = error
            if attempt < max_retries:
                time.sleep(0.25 * (2**attempt))
    del last_error
    return None


def _bounded_ok(url: str, timeout: float, max_retries: int) -> bool:
    """One bounded GET returning True on any 2xx, whatever the body.

    TEI's ``/health`` answers 200 with an empty body, so liveness is the
    status code, not parseable JSON. Never raises.
    """
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                status = response.status
                return isinstance(status, int) and status < 300
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            if attempt < max_retries:
                time.sleep(0.25 * (2**attempt))
    return False


def _probe_reranker(settings: Settings) -> RerankerProbe:
    """Bounded, fail-soft reranker-service probe for the semantic profile.

    Reads the service URL from ``RERANKER_BASE_URL`` (the compose stack's
    configuration channel; ``Settings`` carries no reranker field). Verifies
    ``/health`` and the pinned model identity on ``/info`` (model id AND
    immutable revision); never raises — any failure degrades to
    ``healthy: false`` with a content-free note.
    """
    base_url = os.environ.get(_RERANKER_URL_ENV, _DEFAULT_RERANKER_URL).rstrip("/")
    timeout = min(settings.weaviate_timeout_seconds, _PROBE_TIMEOUT_SECONDS)
    info = _bounded_get(f"{base_url}/info", timeout, _PROBE_MAX_RETRIES)
    health_ok = _bounded_ok(f"{base_url}/health", timeout, _PROBE_MAX_RETRIES)
    if info is None or not health_ok:
        return RerankerProbe(
            healthy=False,
            note="reranker service unreachable (see docs/operations.md)",
        )
    model_id = info.get("model_id")
    model_sha = info.get("model_sha")
    if not isinstance(model_id, str) or not isinstance(model_sha, str):
        return RerankerProbe(
            healthy=False,
            model_id=str(model_id) if model_id is not None else None,
            note="reranker service /info carries no pinned model identity",
        )
    if model_id != RERANKER_MODEL_ID or model_sha != RERANKER_MODEL_REVISION:
        return RerankerProbe(
            healthy=False,
            model_id=model_id,
            note="reranker service model identity does not match the pinned revision",
        )
    return RerankerProbe(
        healthy=True,
        model_id=model_id,
        note=f"reranker {model_id} ready",
    )


def _probe_weaviate(settings: Settings, expected_count: int | None) -> WeaviateInfo:
    """Bounded, fail-soft semantic-stack readiness probe for diagnostics.

    Runs only when the semantic hybrid profile is active; the lexical
    profile reports Weaviate as not active. The probe uses short timeouts
    and a single retry and never raises: any failure degrades to a
    content-free ``connected: false`` note so diagnostics stay usable
    during an outage (mirroring the fail-closed index health contract).
    The embedding service is healthy only when its reported identity is one
    of the pinned identities; the reranker service must match its pinned
    identity (see :func:`_probe_reranker`).
    """
    if settings.retrieval_profile != "weaviate-hybrid-reranked-v1":
        return WeaviateInfo(
            connected=False,
            object_count=None,
            note="weaviate not active for the lexical profile",
        )
    config = settings.build_weaviate_index_config()
    probe_config = WeaviateIndexConfig(
        weaviate_http_url=config.weaviate_http_url,
        weaviate_grpc_url=config.weaviate_grpc_url,
        embedding_base_url=config.embedding_base_url,
        timeout_seconds=min(config.timeout_seconds, _PROBE_TIMEOUT_SECONDS),
        max_retries=_PROBE_MAX_RETRIES,
        collection=config.collection,
    )
    reranker = _probe_reranker(settings)
    try:
        manager = WeaviateIndexManager(
            probe_config,
            build_gateway(probe_config),
            TEIEmbedder(probe_config.embedding_base_url),
        )
        try:
            health = manager.health(None, probe_embedding=False)
        finally:
            manager.close()
    except Exception:
        return WeaviateInfo(
            connected=False,
            object_count=None,
            note="weaviate unreachable (see docs/operations.md)",
        )
    embedding_model_id = health.embedding_model_id
    embedding_service = bool(
        health.embedding_service and embedding_model_id in _EMBEDDING_IDENTITIES
    )
    counts_match = (
        health.object_count == expected_count
        if health.object_count is not None and expected_count is not None
        else None
    )
    state = WeaviateInfo(
        object_count=health.object_count,
        schema_matches=health.schema_matches,
        counts_match=counts_match,
        embedding_service=embedding_service,
        embedding_model_id=embedding_model_id,
        reranker_service=reranker.healthy,
        reranker_model_id=reranker.model_id,
    )
    if health.ready:
        return state.model_copy(
            update={"connected": True, "note": f"weaviate {health.server_version} ready"}
        )
    return state.model_copy(
        update={
            "connected": False,
            "note": "weaviate degraded: " + "; ".join(health.issues[:2]),
        }
    )


def _probe_embedding(settings: Settings) -> bool:
    """Bounded, fail-soft embedding-service probe (``/health``).

    Runs only when the semantic hybrid profile is active (the lexical
    runtime never calls the embedding service). The probe checks the TEI
    status code only (``/health`` carries an empty 200 body) with a short
    timeout and never raises: any failure reports the stage as degraded so
    the operator sees the truth without the probe itself failing
    diagnostics.
    """
    if settings.retrieval_profile != "weaviate-hybrid-reranked-v1":
        return True
    config = settings.build_weaviate_index_config()
    return probe_http_health(config.embedding_base_url, timeout=min(config.timeout_seconds, 2.0))


def _semantic_safety_degraded(settings: Settings) -> bool:
    """True when the semantic safety stage depends on a down embedding service.

    The semantic classifier is hermetic (pinned local encoder) unless
    ``EMBEDDING_SERVICE_URL`` is configured; only then can the safety stage
    degrade, and a failed probe means safety fails closed to the lowest
    authority (abstain) — it never answers.
    """
    if not settings.semantic_safety_enabled or settings.embedding_service_url is None:
        return False
    return not probe_http_health(settings.embedding_service_url, timeout=2.0)


def _degradation_info(settings: Settings, weaviate: WeaviateInfo) -> DegradationInfo:
    """Derive the explicit degradation state from bounded live probes."""
    stages: list[str] = []
    semantic = settings.retrieval_profile == "weaviate-hybrid-reranked-v1"
    if semantic and not weaviate.connected:
        stages.append("weaviate")
    if semantic and not _probe_embedding(settings):
        stages.append("embedding")
    if _semantic_safety_degraded(settings):
        stages.append("semantic_safety")
    return DegradationInfo(
        profile=settings.retrieval_profile,
        degraded_stages=tuple(stages),
    )


def build_health_payload(settings: Settings) -> HealthPayload:
    """Serialize the runtime's health from Settings; never from literals.

    The active retrieval profile and its fingerprint come from Settings and
    the profile contract, so a future default-profile change is reported
    automatically. Invalid Settings raise :class:`ValueError` here (fail
    closed, no silent fallback); a missing or stale corpus degrades the
    corpus and index stages while profile and model stay truthful.

    For the semantic profile the index stage is ready only when the corpus
    is prepared AND the live semantic stack passes (Weaviate connected,
    canonical schema identity, object count == corpus manifest count,
    embedding and reranker identities healthy) — a Weaviate outage yields
    an explicit ``unprepared`` index stage, never a lexical fallback. The
    lexical profile keeps the corpus-only index contract (eval/benchmark).
    """
    profile = settings.build_retrieval_profile()
    model = _model_info(settings)
    corpus_present = _corpus_present(settings)
    try:
        corpus = load_local_corpus(settings.data_dir, settings.docs_dir)
        try:
            manifest = load_manifest(settings.data_dir / "manifest.json")
        except ManifestError:
            manifest = None
        prepared = True
        corpus_fingerprint = corpus.corpus_fingerprint
        index_fingerprint = corpus.index_fingerprint
        evidence_count = len(corpus.evidence_by_id)
        product_chunk_counts = {
            product.value: stats.total_documents
            for product, stats in sorted(corpus.product_stats.items())
        }
        products = {
            product: ProductSourceInfo(
                chunk_count=entry.chunk_count,
                source_revision=entry.source_revision,
                source_sha256=entry.source_sha256,
            )
            for product, entry in sorted((manifest.products if manifest else {}).items())
        }
    except (CorpusUnavailable, OSError, ValueError):
        prepared = False
        corpus_fingerprint = None
        index_fingerprint = None
        evidence_count = 0
        product_chunk_counts = {}
        products = {}
    weaviate = _probe_weaviate(settings, expected_count=evidence_count if prepared else None)
    semantic_profile = settings.retrieval_profile == "weaviate-hybrid-reranked-v1"
    if semantic_profile:
        index_ready = bool(
            prepared
            and weaviate.connected
            and weaviate.schema_matches is True
            and weaviate.counts_match is True
            and weaviate.embedding_service
            and weaviate.reranker_service
        )
    else:
        index_ready = prepared
    index_status: Literal["ready", "unprepared"] = "ready" if index_ready else "unprepared"
    model_ready = model.status in ("ready", "configured")
    checks = ReadinessChecks(corpus=prepared, index=index_ready, model=model_ready)
    weaviate = _probe_weaviate(settings)
    return HealthPayload(
        profile=settings.retrieval_profile,
        semantic_safety_enabled=settings.semantic_safety_enabled,
        prepared=prepared,
        corpus_present=corpus_present,
        corpus_fingerprint=corpus_fingerprint,
        evidence_count=evidence_count,
        product_chunk_counts=product_chunk_counts,
        profile_fingerprint=profile.fingerprint,
        profile_query_planning_mode=settings.query_planning,
        profile_note=(
            "the runtime serves exactly the profile Settings selects; "
            "lexical is the explicit comparison and degraded profile"
        ),
        index_fingerprint=index_fingerprint,
        service=ServiceInfo(
            application_version=_application_version(),
            envelope_schema_version=ENVELOPE_SCHEMA_VERSION,
        ),
        products=products,
        index=IndexInfo(
            backend=_BACKEND_BY_PROFILE.get(settings.retrieval_profile, settings.retrieval_profile),
            status=index_status,
            weaviate=weaviate,
        ),
        model=model,
        readiness=ReadinessInfo(
            ready=all((checks.corpus, checks.index, checks.model)), checks=checks
        ),
        degradation=_degradation_info(settings, weaviate),
    )


async def _probe(settings: Settings) -> SmokePayload:
    """Run one canned query through the real runtime and time it."""
    started = time.monotonic()
    async with ApplicationRuntime(settings) as runtime:
        outcome = await runtime.service.answer(
            UserRequest(query=_SMOKE_QUERY, correlation_id=f"smoke-{uuid.uuid4().hex[:12]}")
        )
    elapsed_ms = round((time.monotonic() - started) * 1_000, 3)
    return SmokePayload(
        disposition=outcome.disposition.value,
        reason=outcome.reason.value,
        elapsed_ms=elapsed_ms,
        note="content-free end-to-end probe: no query, message, or evidence text is emitted",
    )


def build_smoke_payload(settings: Settings) -> SmokePayload:
    """Run the content-free end-to-end smoke probe through the real runtime.

    Operational failures (missing corpus, invalid configuration) propagate
    as typed errors; unexpected defects never reach the caller's output.
    """
    return asyncio.run(_probe(settings))
