"""Canonical Weaviate collection, index manifest, and idempotent reconciliation.

The Weaviate index is a REBUILDABLE INDEX over the canonical evidence
corpus — never a source of truth. This module owns the deterministic
contracts:

- the single ``MonographEvidence`` collection (caller-supplied vectors,
  named vector ``monograph``, no automatic vectorizer);
- the typed index manifest, which records the build ``mode`` explicitly:
  ``hybrid`` manifests pin the embedding identity (Qwen3-Embedding-0.6B
  ONNX, dim 1024, observed pooling, normalization), the embedding
  instruction (none), and the vector checksum — every field deterministic
  and verifiable — while ``lexical`` manifests carry NO embedding identity
  and NO vector checksum (the sparse-only Weaviate BM25 index);
- idempotent reconcile in both modes: schema create/validate, upsert by
  UUIDv5 (objects carry vectors in hybrid mode, ``vector=None`` in lexical
  mode), explicit prune of objects whose evidence IDs are not in the
  manifest, and count + identity verification that exits nonzero on any
  mismatch — hybrid also verifies the live vector checksum against the
  manifest, lexical verifies vector absence and canonical property
  identity instead;
- the fail-closed typed failure taxonomy (service unavailable, auth/status,
  stale schema, wrong dimension, malformed objects, cancellation).

The Weaviate SDK is deliberately never imported here: the SDK-backed gateway
lives in ``adapters/retrieval/weaviate.py`` (provider-sdk-confinement), and
every function in this module operates against the :class:`WeaviateGateway`
protocol so the logic is unit-testable without a server.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion.manifest import (
    ManifestError,
    atomic_write_bytes,
    load_manifest,
    validate_corpus,
)
from healthcare_rag.ingestion.models import ChunkRecord, CorpusManifest
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity
from healthcare_rag.retrieval.fingerprints import (
    evidence_uuid,
    stable_hash,
    validate_embedding_vector,
    vector_checksum,
)

COLLECTION_NAME: Literal["MonographEvidence"] = "MonographEvidence"
VECTOR_NAME: Literal["monograph"] = "monograph"
SCHEMA_VERSION: Literal["1"] = "1"

#: The two supported index build modes. ``hybrid`` is the strict reference
#: path (embedding identity + vector checksum pinned in the manifest);
#: ``lexical`` builds the sparse-only Weaviate BM25 index with no vectors
#: and no embedding contract. A manifest's mode is immutable and the
#: reconcile/verify paths dispatch on it — a run never switches modes.
IndexMode = Literal["lexical", "hybrid"]

# Pinned embedding identity (mirrors the Makefile/operations pins: the ONNX
# export is derived once from this exact HF revision and served by TEI).
EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_MODEL_REVISION = "c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"
EMBEDDING_DIMENSION = 1024
# Observed pooling of the pinned TEI export (1_Pooling/config.json +
# live /info: "pooling": "last_token"), recorded so the manifest never
# mislabels the served model.
EMBEDDING_POOLING = "last_token"
EMBEDDING_INSTRUCTION: str | None = None
EMBEDDED_FIELD = "contextualized"

_EMBED_PATH = "/embed"
_INFO_PATH = "/info"
_HEALTH_PATH = "/health"


class WeaviateIndexError(Exception):
    """Base class for typed Weaviate index failures (fail closed)."""


class WeaviateUnavailableError(WeaviateIndexError):
    """The Weaviate service is unreachable or returned a transient status error."""


class WeaviateAuthError(WeaviateIndexError):
    """Weaviate rejected the connection credentials or permission (401/403)."""


class WeaviateSchemaError(WeaviateIndexError):
    """The collection is missing or its schema does not match the canonical schema."""


class StaleIndexError(WeaviateIndexError):
    """The live index disagrees with the manifest (count/fingerprint drift)."""


class EmbeddingServiceError(WeaviateIndexError):
    """The embedding service is unreachable or returned an invalid response."""


class EmbeddingDimensionError(EmbeddingServiceError):
    """The embedding service returned vectors with the wrong dimension."""


class ManifestMismatchError(WeaviateIndexError):
    """The index manifest disagrees with the canonical corpus or itself."""


class VectorChecksumMismatchError(WeaviateIndexError):
    """Live index vectors do not match the manifest's pinned vector checksum."""


class IndexCancelledError(WeaviateIndexError):
    """The index operation was cancelled between batches (typed cancellation)."""


class SchemaProperty(StrictModel):
    """One canonical collection property definition (minimal, deterministic)."""

    name: str = Field(min_length=1, max_length=64)
    data_type: Literal["text", "int", "text[]"]
    index_filterable: bool = True
    index_searchable: bool = True


class MonographEvidenceSchema(StrictModel):
    """The canonical ``MonographEvidence`` collection definition.

    ``canonical_payload`` and ``hash`` are the deterministic identity of the
    schema: the same definition always hashes to the same value, and a live
    collection matches only when the server-side minimal shape hashes
    identically (see :meth:`matches_server`).
    """

    class_name: Literal["MonographEvidence"] = COLLECTION_NAME
    vector_name: Literal["monograph"] = VECTOR_NAME
    distance: Literal["cosine"] = "cosine"
    properties: tuple[SchemaProperty, ...] = (
        SchemaProperty(
            name="evidence_id", data_type="text", index_filterable=True, index_searchable=False
        ),
        SchemaProperty(
            name="product", data_type="text", index_filterable=True, index_searchable=False
        ),
        SchemaProperty(
            name="source_sha256", data_type="text", index_filterable=True, index_searchable=False
        ),
        SchemaProperty(
            name="source_revision", data_type="text", index_filterable=True, index_searchable=False
        ),
        SchemaProperty(name="page", data_type="int", index_filterable=True, index_searchable=False),
        SchemaProperty(
            name="page_numbers", data_type="text[]", index_filterable=False, index_searchable=False
        ),
        SchemaProperty(
            name="heading_path", data_type="text", index_filterable=False, index_searchable=True
        ),
        SchemaProperty(
            name="section", data_type="text", index_filterable=False, index_searchable=False
        ),
        SchemaProperty(
            name="chunk_text", data_type="text", index_filterable=False, index_searchable=True
        ),
        SchemaProperty(
            name="contextualized", data_type="text", index_filterable=False, index_searchable=True
        ),
    )

    def canonical_payload(self) -> dict[str, object]:
        """The minimal canonical shape both sides of the comparison hash.

        Properties are emitted sorted by name so a live collection (whose
        property order is server-defined) hashes identically to the
        definition.
        """
        properties = [
            {
                "name": prop.name,
                "data_type": prop.data_type,
                "index_filterable": prop.index_filterable,
                "index_searchable": prop.index_searchable,
            }
            for prop in self.properties
        ]
        return {
            "class": self.class_name,
            "vectorizer": None,
            "vector_config": {self.vector_name: {"distance": self.distance, "vectorizer": "none"}},
            "properties": sorted(properties, key=lambda item: str(item["name"])),
        }

    @property
    def hash(self) -> str:
        """SHA-256 over the canonical schema payload."""
        return stable_hash(self.canonical_payload())

    def matches_server(self, server: Mapping[str, object]) -> bool:
        """True when a live collection's minimal config equals this schema.

        ``server`` is the gateway-extracted minimal config (see
        :class:`WeaviateGateway.collection_config`); only the fields named in
        ``canonical_payload`` participate, so server-added defaults never
        affect the comparison.
        """
        raw_properties = server.get("properties")
        if not isinstance(raw_properties, list):
            raise WeaviateSchemaError("live collection config carries no properties")

        def property_key(item: object) -> str:
            if not isinstance(item, Mapping):
                raise WeaviateSchemaError("live collection property is malformed")
            name = item.get("name")
            if not isinstance(name, str):
                raise WeaviateSchemaError("live collection property has no name")
            return name

        payload: dict[str, object] = {
            "class": server.get("class"),
            "vectorizer": server.get("vectorizer"),
            "vector_config": server.get("vector_config"),
            "properties": sorted(raw_properties, key=property_key),
        }
        return stable_hash(payload) == self.hash


class WeaviateIndexConfig(StrictModel):
    """Endpoint and batching configuration for the index tooling.

    Defaults are the host-loopback dev endpoints (the compose stack publishes
    loopback-only host ports); the app container overrides them with the
    service DNS names via the documented environment variables.
    """

    weaviate_http_url: str = "http://127.0.0.1:8080"
    weaviate_grpc_url: str = "127.0.0.1:50051"
    # None means the embedding service is not configured (see Settings).
    embedding_base_url: str | None = "http://127.0.0.1:8001"
    embedding_reported_model_id: str = EMBEDDING_MODEL_ID
    batch_size: int = Field(default=8, ge=1, le=64)
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=60.0, gt=0)
    collection: str = COLLECTION_NAME

    @field_validator("weaviate_http_url", "embedding_base_url")
    @classmethod
    def _http_urls(cls, value: str | None) -> str | None:
        """Require http(s) URLs with no trailing slash; None stays unset."""
        if value is None:
            return None
        if not value.startswith(("http://", "https://")):
            raise ValueError("urls must start with http:// or https://")
        return value.rstrip("/")


class EmbeddingManifest(StrictModel):
    """Pinned embedding identity recorded in the index manifest."""

    identity: EmbeddingModelIdentity
    pooling: str = Field(min_length=1)
    embedded_field: str = Field(min_length=1)
    instruction: str | None = None


class WeaviateIndexManifest(StrictModel):
    """Deterministic, verifiable description of one built index.

    Every field derives from canonical inputs (corpus records, the schema,
    and — in hybrid mode — the pinned embedding identity and the produced
    vectors), so building the same corpus in the same mode yields a
    byte-identical manifest. ``mode`` is explicit and immutable: a
    ``hybrid`` manifest pins the embedding identity and vector checksum; a
    ``lexical`` manifest (Weaviate BM25, no vectors) carries neither, and
    the mode-consistency validator rejects a manifest that mixes the two.
    ``fingerprint`` is the SHA-256 of the manifest's own canonical JSON.
    """

    schema_version: Literal["1"] = SCHEMA_VERSION
    kind: Literal["weaviate-index-manifest"] = "weaviate-index-manifest"
    collection: str = COLLECTION_NAME
    vector_name: str = VECTOR_NAME
    mode: IndexMode = "hybrid"
    corpus_fingerprint: str = Field(min_length=64, max_length=64)
    index_fingerprint: str = Field(min_length=64, max_length=64)
    schema_hash: str = Field(min_length=64, max_length=64)
    evidence_ids: tuple[str, ...]
    object_count: int = Field(ge=0)
    products: dict[str, int]
    embedding: EmbeddingManifest | None = None
    vector_checksum: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("products")
    @classmethod
    def _non_negative_counts(cls, value: dict[str, int]) -> dict[str, int]:
        """Reject negative per-product counts before they reach verification."""
        if any(count < 0 for count in value.values()):
            raise ValueError("per-product counts must be non-negative")
        return value

    @model_validator(mode="after")
    def _mode_consistent(self) -> WeaviateIndexManifest:
        """Require the embedding contract to match the declared mode.

        A hybrid index pins its embedding identity and vector checksum; a
        lexical index (Weaviate BM25) must not claim either. This validator
        runs at every construction and JSON parse, so a manifest that mixes
        the contracts fails closed before verification.
        """
        if self.mode == "hybrid":
            if self.embedding is None or self.vector_checksum is None:
                raise ValueError(
                    "hybrid index manifests require an embedding identity and vector checksum"
                )
        elif self.embedding is not None or self.vector_checksum is not None:
            raise ValueError(
                "lexical index manifests must not carry an embedding identity or vector checksum"
            )
        return self

    def verify_self(self) -> None:
        """Fail closed on an internally inconsistent manifest."""
        if self.object_count != len(self.evidence_ids):
            raise ManifestMismatchError(
                "index manifest object_count disagrees with its evidence list"
            )
        if sum(self.products.values()) != self.object_count:
            raise ManifestMismatchError(
                "index manifest per-product counts disagree with object_count"
            )
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ManifestMismatchError("index manifest evidence ids are not unique")
        if self.schema_hash != MonographEvidenceSchema().hash:
            raise ManifestMismatchError("index manifest schema hash is stale")
        if self.mode == "hybrid":
            if self.embedding is None or self.vector_checksum is None:
                raise ManifestMismatchError(
                    "hybrid index manifest lacks its embedding identity or vector checksum"
                )
        elif self.embedding is not None or self.vector_checksum is not None:
            raise ManifestMismatchError(
                "lexical index manifest carries an embedding identity or vector checksum"
            )

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the manifest's canonical JSON (self-identity)."""
        return stable_hash(self.model_dump(mode="json"))


def object_properties(record: ChunkRecord) -> dict[str, object]:
    """Canonical Weaviate properties for one chunk record (deterministic)."""
    return {
        "evidence_id": record.chunk_id,
        "product": record.product.value,
        "source_sha256": record.source_sha256,
        "source_revision": record.source_revision,
        "page": record.page_numbers[0] if record.page_numbers else 0,
        "page_numbers": [str(page) for page in record.page_numbers],
        "heading_path": "/".join(record.heading_path),
        "section": record.heading_path[-1] if record.heading_path else "",
        "chunk_text": record.text,
        "contextualized": record.contextualized,
    }


@dataclass(frozen=True)
class GatewayObject:
    """One object as the gateway exchanges it (uuid + properties + vector)."""

    uuid: UUID
    properties: Mapping[str, object]
    vector: tuple[float, ...] | None = None


@dataclass(frozen=True)
class GatewayHit:
    """One hybrid-search hit with its finite scores and explain diagnostics."""

    uuid: UUID
    properties: Mapping[str, object]
    score: float
    distance: float | None
    explain: str | None


@runtime_checkable
class WeaviateGateway(Protocol):
    """The minimal live-Weaviate surface the index tooling needs.

    Implementations (the SDK-backed gateway in ``adapters/retrieval/weaviate.py``)
    translate SDK-level connection and auth failures into
    :class:`WeaviateUnavailableError` / :class:`WeaviateAuthError`; this
    module never imports the SDK.
    """

    def is_ready(self) -> bool: ...

    def server_version(self) -> str: ...

    def collection_exists(self, name: str) -> bool: ...

    def collection_config(self, name: str) -> dict[str, object]: ...

    def create_collection(self, schema: MonographEvidenceSchema) -> None: ...

    def upsert_objects(self, objects: Sequence[GatewayObject]) -> None: ...

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[GatewayObject, ...]: ...

    def delete_objects_by_id(self, ids: Sequence[UUID]) -> None: ...

    def count_objects(self) -> int: ...

    def hybrid_search(
        self,
        *,
        query: str,
        vector: Sequence[float],
        alpha: float,
        limit: int,
        products: Sequence[Product],
        query_properties: Sequence[str],
    ) -> tuple[GatewayHit, ...]: ...

    def close(self) -> None: ...


class TEIEmbedder:
    """Sync TEI OpenAI-compatible ``/embed`` client with bounded retries.

    The response contract is pinned to the verified TEI 1.9.3 wire shape:
    a bare JSON array of arrays. Every returned vector is checked for exact
    dimension, finiteness, and unit norm before it is returned — a wrong
    dimension raises :class:`EmbeddingDimensionError`, anything else invalid
    raises :class:`EmbeddingServiceError`. Only transient failures (network
    errors, 429/5xx) are retried, with exponential backoff bounded by
    ``max_retries``; client errors fail immediately.
    """

    def __init__(self, base_url: str, *, max_retries: int = 3, timeout: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._timeout = timeout

    def _request(self, method: str, path: str, payload: object | None) -> object:
        """One bounded-retry HTTP request; typed failures on exhaustion."""
        url = f"{self._base_url}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    text = response.read().decode("utf-8")
                    # TEI's /health answers 200 with an empty body; that is a
                    # healthy signal, not a malformed payload.
                    if not text.strip():
                        return {}
                    return json.loads(text)
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                if error.code in (401, 403):
                    raise WeaviateAuthError(
                        f"embedding service rejected credentials ({error.code})"
                    ) from error
                raise EmbeddingServiceError(
                    f"embedding service returned status {error.code}"
                ) from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < self._max_retries:
                    last_error = error
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise EmbeddingServiceError("embedding service is unreachable") from (
                    last_error or error
                )
        raise EmbeddingServiceError("embedding service is unreachable") from last_error

    def health(self) -> dict[str, object]:
        """TEI /health payload (raises EmbeddingServiceError when down)."""
        result = self._request("GET", _HEALTH_PATH, None)
        if not isinstance(result, dict):
            raise EmbeddingServiceError("embedding service /health returned an unexpected shape")
        return result

    def info(self) -> dict[str, object]:
        """TEI /info payload (model identity/readiness)."""
        result = self._request("GET", _INFO_PATH, None)
        if not isinstance(result, dict):
            raise EmbeddingServiceError("embedding service /info returned an unexpected shape")
        return result

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Embed ``texts`` in input order with exact-dimension verification."""
        if not texts:
            return ()
        result = self._request("POST", _EMBED_PATH, {"inputs": list(texts)})
        if not isinstance(result, list) or len(result) != len(texts):
            raise EmbeddingServiceError("embedding service returned an unexpected response shape")
        vectors: list[tuple[float, ...]] = []
        for index, raw in enumerate(result):
            if not isinstance(raw, list):
                raise EmbeddingServiceError("embedding service returned a malformed vector")
            try:
                vectors.append(
                    validate_embedding_vector(
                        raw,
                        dimension=EMBEDDING_DIMENSION,
                        normalize_embeddings=True,
                    )
                )
            except ValueError as error:
                if f"expected {EMBEDDING_DIMENSION}" in str(error):
                    raise EmbeddingDimensionError(
                        f"embedding dimension mismatch at input {index}"
                    ) from error
                raise EmbeddingServiceError(
                    f"embedding service returned an invalid vector at input {index}"
                ) from error
        return tuple(vectors)


def canonical_record_order(records: Sequence[ChunkRecord]) -> tuple[ChunkRecord, ...]:
    """Deterministic canonical order: product, then chunk ID."""
    return tuple(sorted(records, key=lambda record: (record.product.value, record.chunk_id)))


def embed_corpus(
    records: Sequence[ChunkRecord],
    embedder: TEIEmbedder,
    *,
    batch_size: int,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Embed every canonical record's retrieval text in canonical order.

    Vectors are produced in the same order the manifest lists its evidence
    IDs, so the vector checksum is deterministic. ``should_cancel`` is
    checked between batches and raises :class:`IndexCancelled` (typed
    cancellation).
    """
    ordered = canonical_record_order(records)
    vectors: list[tuple[float, ...]] = []
    for start in range(0, len(ordered), batch_size):
        if should_cancel is not None and should_cancel():
            raise IndexCancelledError("index build cancelled between batches")
        batch = ordered[start : start + batch_size]
        vectors.extend(embedder.embed(tuple(record.contextualized for record in batch)))
    return tuple(vectors)


def build_manifest(
    records: Sequence[ChunkRecord],
    corpus_manifest: CorpusManifest,
    schema: MonographEvidenceSchema,
    vectors: Sequence[Sequence[float]],
    *,
    mode: IndexMode = "hybrid",
) -> WeaviateIndexManifest:
    """Derive the deterministic index manifest from canonical inputs.

    ``mode`` selects the embedding contract: ``hybrid`` pins the embedding
    identity and the vector checksum over ``vectors`` (which must cover
    every canonical record in order); ``lexical`` records no embedding
    identity and no vector checksum — the sparse-only BM25 index. The same
    corpus in the same mode always yields the same manifest bytes.
    """
    ordered = canonical_record_order(records)
    counts: dict[str, int] = {}
    for record in ordered:
        counts[record.product.value] = counts.get(record.product.value, 0) + 1
    if mode == "hybrid" and len(vectors) != len(ordered):
        raise ManifestMismatchError("vector count disagrees with canonical record count")
    embedding: EmbeddingManifest | None = None
    checksum: str | None = None
    if mode == "hybrid":
        embedding = EmbeddingManifest(
            identity=EmbeddingModelIdentity(
                model_id=EMBEDDING_MODEL_ID,
                model_revision=EMBEDDING_MODEL_REVISION,
                dimension=EMBEDDING_DIMENSION,
                normalize_embeddings=True,
            ),
            pooling=EMBEDDING_POOLING,
            embedded_field=EMBEDDED_FIELD,
            instruction=EMBEDDING_INSTRUCTION,
        )
        checksum = vector_checksum(vectors)
    return WeaviateIndexManifest(
        schema_version=SCHEMA_VERSION,
        collection=COLLECTION_NAME,
        vector_name=VECTOR_NAME,
        mode=mode,
        corpus_fingerprint=corpus_manifest.corpus_fingerprint,
        index_fingerprint=corpus_manifest.index_fingerprint.digest,
        schema_hash=schema.hash,
        evidence_ids=tuple(record.chunk_id for record in ordered),
        object_count=len(ordered),
        products=counts,
        embedding=embedding,
        vector_checksum=checksum,
    )


def write_index_manifest(path: Path, manifest: WeaviateIndexManifest) -> None:
    """Write the manifest atomically in deterministic sorted-key JSON.

    ``None`` fields are omitted from the serialized bytes: a lexical
    manifest (which carries no embedding identity and no vector checksum)
    never claims an embedding contract on disk, while a hybrid manifest
    serializes every field (the pre-mode fields plus the explicit
    ``mode: \"hybrid\"`` marker).
    """
    payload = (
        json.dumps(manifest.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
    atomic_write_bytes(path, payload)


def load_index_manifest(path: Path) -> WeaviateIndexManifest:
    """Load and strictly validate an index manifest; typed failure otherwise."""
    from pydantic import ValidationError

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ManifestMismatchError(f"index manifest is unreadable: {path.name}") from error
    try:
        manifest = WeaviateIndexManifest.model_validate_json(raw)
    except ValidationError as error:
        raise ManifestMismatchError(
            f"index manifest failed schema validation: {path.name}"
        ) from error
    manifest.verify_self()
    return manifest


class ReconcileReport(StrictModel):
    """Outcome of one idempotent reconcile run (deterministic fields only).

    ``checksum_verified`` is ``None`` for a lexical index: vector-checksum
    verification does not apply when the index carries no vectors, so the
    report never claims a checksum was checked (or failed) for a sparse
    index.
    """

    created_collection: bool
    upserted: int
    pruned: int
    verified_count: int
    checksum_verified: bool | None = None
    schema_hash: str
    products: dict[str, int]


class WeaviateHealth(StrictModel):
    """Fail-closed health snapshot of the index and its model services."""

    ready: bool
    server_version: str | None = None
    collection_exists: bool = False
    schema_matches: bool | None = None
    object_count: int | None = None
    expected_count: int | None = None
    counts_match: bool | None = None
    embedding_service: bool = False
    embedding_model_id: str | None = None
    embedding_dimension: int | None = None
    embedding_normalized: bool | None = None
    issues: tuple[str, ...] = ()


class WeaviateIndexManager:
    """Reconcile and health operations over the gateway protocol.

    All methods fail closed: any disagreement with the manifest or the
    canonical schema raises a typed error instead of returning partial state.
    """

    def __init__(
        self,
        config: WeaviateIndexConfig,
        gateway: WeaviateGateway,
        embedder: TEIEmbedder,
    ) -> None:
        self._config = config
        self._gateway = gateway
        self._embedder = embedder
        self._schema = MonographEvidenceSchema()

    @property
    def gateway(self) -> WeaviateGateway:
        """The live gateway this manager operates on (test wiring)."""
        return self._gateway

    def close(self) -> None:
        """Close the gateway (idempotent; the CLI owns the manager)."""
        self._gateway.close()

    def ensure_schema(self, *, create_if_missing: bool = True) -> bool:
        """Create the canonical collection or verify an existing one.

        Returns True when the collection was created, False when it already
        existed and matched. A live collection whose minimal config does not
        match the canonical schema raises :class:`WeaviateSchemaError` —
        a stale schema is never silently reused.
        """
        name = self._config.collection
        if not self._gateway.collection_exists(name):
            if not create_if_missing:
                raise WeaviateSchemaError(
                    f"collection {name} does not exist (create_if_missing=False)"
                )
            self._gateway.create_collection(self._schema)
            return True
        server = self._gateway.collection_config(name)
        if not self._schema.matches_server(server):
            raise WeaviateSchemaError(
                f"collection {name} schema does not match the canonical schema; "
                "drop and recreate the collection before reconciling"
            )
        return False

    def _upsert(
        self,
        manifest: WeaviateIndexManifest,
        records: Sequence[ChunkRecord],
        vectors: Sequence[Sequence[float]],
        should_cancel: Callable[[], bool] | None,
    ) -> None:
        """Idempotent upsert by UUIDv5 in canonical order (batch, cancellable).

        Objects carry their embedding vector in hybrid mode and ``None`` in
        lexical mode — a lexical index never stores vectors, so the same
        collection serves sparse-only BM25.
        """
        ordered = canonical_record_order(records)
        for start in range(0, len(ordered), self._config.batch_size):
            if should_cancel is not None and should_cancel():
                raise IndexCancelledError("index reconcile cancelled between batches")
            batch = ordered[start : start + self._config.batch_size]
            objects = [
                GatewayObject(
                    uuid=evidence_uuid(record.chunk_id),
                    properties=object_properties(record),
                    vector=(None if manifest.mode == "lexical" else tuple(vectors[index])),
                )
                for index, record in enumerate(batch, start=start)
            ]
            self._gateway.upsert_objects(objects)

    def _prune(self, manifest: WeaviateIndexManifest) -> int:
        """Delete objects whose evidence IDs (or UUIDs) are not canonical.

        Explicit prune: an object survives only when its evidence ID is in
        the manifest AND its UUID is exactly the deterministic UUIDv5 of that
        ID — orphans and duplicates are removed, never silently retained.
        """
        manifest_ids = set(manifest.evidence_ids)
        fetched = self._gateway.fetch_all_objects(include_vectors=False)
        to_delete = [
            obj.uuid
            for obj in fetched
            if str(obj.properties.get("evidence_id", "")) not in manifest_ids
            or evidence_uuid(str(obj.properties.get("evidence_id", ""))) != obj.uuid
        ]
        for start in range(0, len(to_delete), 100):
            self._gateway.delete_objects_by_id(to_delete[start : start + 100])
        return len(to_delete)

    def _verify(self, manifest: WeaviateIndexManifest, records: Sequence[ChunkRecord]) -> None:
        """Count + identity verification; typed failure on any mismatch.

        Hybrid mode also verifies the live vector checksum against the
        manifest (model-drift detection). Lexical mode verifies the same
        count, per-product parity, UUID/evidence identity, uniqueness, and
        canonical property identity against the corpus records. Existing
        vectors are ignored so a previously hybrid collection remains a valid
        sparse BM25 index while embeddings are unavailable.
        """
        count = self._gateway.count_objects()
        if count != manifest.object_count:
            raise ManifestMismatchError(
                f"object count mismatch after reconcile: {count} != {manifest.object_count}"
            )
        fetched = self._gateway.fetch_all_objects(include_vectors=manifest.mode == "hybrid")
        if len(fetched) != manifest.object_count:
            raise ManifestMismatchError("fetched object count disagrees with manifest")
        if manifest.mode == "hybrid":
            by_evidence: dict[str, tuple[float, ...]] = {}
            counts: dict[str, int] = {}
            for obj in fetched:
                evidence_id = str(obj.properties.get("evidence_id", ""))
                product = str(obj.properties.get("product", ""))
                if obj.uuid != evidence_uuid(evidence_id):
                    raise ManifestMismatchError("object UUID does not match its evidence ID")
                if evidence_id not in manifest.evidence_ids:
                    raise ManifestMismatchError(
                        "index contains an evidence ID outside the manifest"
                    )
                if evidence_id in by_evidence:
                    raise ManifestMismatchError("index contains a duplicate evidence ID")
                if obj.vector is None:
                    raise ManifestMismatchError("index object carries no vector")
                by_evidence[evidence_id] = obj.vector
                counts[product] = counts.get(product, 0) + 1
            if counts != manifest.products:
                raise ManifestMismatchError("per-product object counts disagree with manifest")
            ordered_vectors = tuple(by_evidence[eid] for eid in manifest.evidence_ids)
            if vector_checksum(ordered_vectors) != manifest.vector_checksum:
                raise VectorChecksumMismatchError(
                    "live index vectors do not match the manifest vector checksum; "
                    "the embedding model or index state has drifted"
                )
            return
        # Lexical mode: verify identity and canonical properties instead of a
        # vector checksum. Retrieval does not request or use stored vectors.
        by_evidence_props: dict[str, Mapping[str, object]] = {}
        lexical_counts: dict[str, int] = {}
        for obj in fetched:
            evidence_id = str(obj.properties.get("evidence_id", ""))
            product = str(obj.properties.get("product", ""))
            if obj.uuid != evidence_uuid(evidence_id):
                raise ManifestMismatchError("object UUID does not match its evidence ID")
            if evidence_id not in manifest.evidence_ids:
                raise ManifestMismatchError("index contains an evidence ID outside the manifest")
            if evidence_id in by_evidence_props:
                raise ManifestMismatchError("index contains a duplicate evidence ID")
            by_evidence_props[evidence_id] = obj.properties
            lexical_counts[product] = lexical_counts.get(product, 0) + 1
        if lexical_counts != manifest.products:
            raise ManifestMismatchError("per-product object counts disagree with manifest")
        canonical_properties = {record.chunk_id: object_properties(record) for record in records}
        for evidence_id in manifest.evidence_ids:
            if dict(by_evidence_props[evidence_id]) != canonical_properties[evidence_id]:
                raise ManifestMismatchError(
                    "index object properties disagree with the canonical corpus"
                )

    def reconcile(
        self,
        manifest: WeaviateIndexManifest,
        records: Sequence[ChunkRecord],
        vectors: Sequence[Sequence[float]],
        *,
        prune: bool = True,
        should_cancel: Callable[[], bool] | None = None,
    ) -> ReconcileReport:
        """One idempotent reconcile: schema, upsert, prune, verify.

        The mode is read from the manifest and never switches mid-run. In
        hybrid mode the freshly embedded ``vectors`` must match the
        manifest's pinned vector checksum (model-drift detection) before
        anything is written, and the live vectors are re-verified after
        reconcile. In lexical mode no vectors are supplied: objects are
        upserted with ``vector=None`` and verification covers count, identity,
        and canonical property identity. Running reconcile
        twice against the same manifest is a no-op apart from the
        idempotent upsert: same UUIDs, same objects, zero prunes, same
        verification.
        """
        manifest.verify_self()
        if len(records) != manifest.object_count:
            raise ManifestMismatchError("canonical record count disagrees with manifest")
        if manifest.mode == "hybrid" and vector_checksum(vectors) != manifest.vector_checksum:
            raise VectorChecksumMismatchError(
                "freshly embedded vectors do not match the manifest checksum; "
                "re-run 'index build' against the pinned model"
            )
        created = self.ensure_schema()
        self._upsert(manifest, records, vectors, should_cancel)
        pruned = self._prune(manifest) if prune else 0
        self._verify(manifest, records)
        return ReconcileReport(
            created_collection=created,
            upserted=manifest.object_count,
            pruned=pruned,
            verified_count=manifest.object_count,
            checksum_verified=None if manifest.mode == "lexical" else True,
            schema_hash=manifest.schema_hash,
            products=dict(manifest.products),
        )

    def health(
        self,
        manifest: WeaviateIndexManifest | None = None,
        *,
        probe_embedding: bool = True,
    ) -> WeaviateHealth:
        """Fail-closed health snapshot (never raises for degraded services)."""
        issues: list[str] = []
        server_version: str | None = None
        try:
            ready = self._gateway.is_ready()
        except WeaviateIndexError as error:
            issues.append(f"weaviate unreachable: {error}")
            ready = False
        if ready:
            try:
                server_version = self._gateway.server_version()
            except WeaviateIndexError as error:
                issues.append(f"weaviate version check failed: {error}")
        collection_exists = False
        schema_matches: bool | None = None
        object_count: int | None = None
        if ready:
            try:
                collection_exists = self._gateway.collection_exists(self._config.collection)
                if collection_exists:
                    schema_matches = self._schema.matches_server(
                        self._gateway.collection_config(self._config.collection)
                    )
                    object_count = self._gateway.count_objects()
            except WeaviateIndexError as error:
                issues.append(f"weaviate schema/count check failed: {error}")
        expected_count = manifest.object_count if manifest is not None else None
        counts_match = (
            object_count == expected_count
            if object_count is not None and expected_count is not None
            else None
        )
        embedding_service = False
        embedding_model_id: str | None = None
        embedding_dimension: int | None = None
        embedding_normalized: bool | None = None
        try:
            embedding_model_id = str(self._embedder.info().get("model_id", "")) or None
            if embedding_model_id is None:
                issues.append("embedding service /info carries no model id")
            else:
                embedding_service = True
        except WeaviateIndexError as error:
            issues.append(f"embedding service unavailable: {error}")
        if embedding_service and probe_embedding:
            try:
                vector = self._embedder.embed(("health probe",))[0]
                embedding_dimension = len(vector)
                norm = math.sqrt(sum(value * value for value in vector))
                embedding_normalized = abs(norm - 1.0) <= 1e-3
            except WeaviateIndexError as error:
                issues.append(f"embedding probe failed: {error}")
        if not ready:
            issues.append("weaviate is not ready")
        if collection_exists and schema_matches is False:
            issues.append("collection schema does not match the canonical schema")
        if counts_match is False:
            issues.append("object count disagrees with the manifest")
        return WeaviateHealth(
            ready=ready and embedding_service and not issues,
            server_version=server_version,
            collection_exists=collection_exists,
            schema_matches=schema_matches,
            object_count=object_count,
            expected_count=expected_count,
            counts_match=counts_match,
            embedding_service=embedding_service,
            embedding_model_id=embedding_model_id,
            embedding_dimension=embedding_dimension,
            embedding_normalized=embedding_normalized,
            issues=tuple(issues),
        )


def load_corpus(data_dir: Path, docs_dir: Path) -> tuple[CorpusManifest, tuple[ChunkRecord, ...]]:
    """Load and validate the canonical corpus; typed failure otherwise."""
    try:
        manifest = load_manifest(data_dir / "manifest.json")
        records = validate_corpus(manifest, data_dir, docs_dir)
    except (ManifestError, OSError) as error:
        raise ManifestMismatchError("canonical corpus is missing, stale, or invalid") from (
            error.__cause__ if error.__cause__ is not None else error
        )
    return manifest, records
