"""Single owner of the Weaviate index schema, the index-admin SDK gateway, the index
manager (manifest, embed, upsert, prune, reconcile, verify), and the
`healthcare-rag index` command. The embedding identity constants and the HTTP
embedding client live in `retrieval/embedding.py`
(read lazily to keep the import graph acyclic).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import Field, field_validator, model_validator
from weaviate import WeaviateClient
from weaviate.collections import Collection
from weaviate.collections.classes.config import (
    Configure,
    DataType,
    Property,
    VectorDistances,
)
from weaviate.collections.classes.data import DataObject
from weaviate.collections.classes.filters import Filter
from weaviate.collections.classes.types import WeaviateField
from weaviate.exceptions import (
    UnexpectedStatusCodeError,
    WeaviateBaseError,
    WeaviateConnectionError,
    WeaviateInvalidInputError,
)

from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion import (
    ChunkRecord,
    CorpusManifest,
    ManifestError,
    atomic_write_bytes,
    load_manifest,
    validate_corpus,
)
from healthcare_rag.retrieval.candidates import EmbeddingModelIdentity
from healthcare_rag.retrieval.fingerprints import (
    EmbeddingVectorError,
    evidence_uuid,
    stable_hash,
    validate_embedding_vector,
)

if TYPE_CHECKING:
    from healthcare_rag.config import Settings
    from healthcare_rag.retrieval.embedding import SyncEmbedder, TEIEmbedder

COLLECTION_NAME: Literal["MonographEvidence"] = "MonographEvidence"
VECTOR_NAME: Literal["monograph"] = "monograph"
SCHEMA_VERSION: Literal["1"] = "1"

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

#: The two supported index build modes. ``hybrid`` is the strict reference
#: path (embedding identity + complete vector coverage verified in the
#: manifest); ``lexical`` builds the sparse-only Weaviate BM25 index with no
#: vectors and no embedding contract. A manifest's mode is immutable and the
#: reconcile/verify paths dispatch on it — a run never switches modes.
IndexMode = Literal["lexical", "hybrid"]


def _default_reported_model_id() -> str:
    """The pinned embedding model id, resolved lazily at construction."""
    from healthcare_rag.retrieval.embedding import EMBEDDING_MODEL_ID

    return EMBEDDING_MODEL_ID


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


class ManifestMismatchError(WeaviateIndexError):
    """The index manifest disagrees with the canonical corpus or itself."""


class IndexCancelledError(WeaviateIndexError):
    """The index operation was cancelled between batches (typed cancellation)."""


class SchemaProperty(StrictModel):
    """One canonical collection property definition (minimal, deterministic)."""

    name: str = Field(min_length=1, max_length=64)
    data_type: Literal["text", "int", "text[]"]
    index_filterable: bool = True
    index_searchable: bool = True


class MonographEvidenceSchema(StrictModel):
    """The canonical ``MonographEvidence`` collection definition."""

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
        """The minimal canonical shape both sides of the comparison hash."""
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
        """True when a live collection's minimal config equals this schema."""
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
    """Endpoint and batching configuration for the index tooling."""

    weaviate_http_url: str = "http://127.0.0.1:8080"
    weaviate_grpc_url: str = "127.0.0.1:50051"
    # None means the embedding service is not configured (see Settings).
    embedding_base_url: str | None = "http://127.0.0.1:8001"
    embedding_reported_model_id: str = Field(default_factory=_default_reported_model_id)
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
    """Deterministic, verifiable description of one built index."""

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

    @field_validator("products")
    @classmethod
    def _non_negative_counts(cls, value: dict[str, int]) -> dict[str, int]:
        """Reject negative per-product counts before they reach verification."""
        if any(count < 0 for count in value.values()):
            raise ValueError("per-product counts must be non-negative")
        return value

    @model_validator(mode="after")
    def _mode_consistent(self) -> WeaviateIndexManifest:
        """Require the embedding contract to match the declared mode."""
        if self.mode == "hybrid" and self.embedding is None:
            raise ValueError("hybrid index manifests require an embedding identity")
        if self.mode == "lexical" and self.embedding is not None:
            raise ValueError("lexical index manifests must not carry an embedding identity")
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
        if self.mode == "hybrid" and self.embedding is None:
            raise ManifestMismatchError("hybrid index manifest lacks its embedding identity")
        if self.mode == "lexical" and self.embedding is not None:
            raise ManifestMismatchError("lexical index manifest carries an embedding identity")

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the manifest's canonical JSON (self-identity)."""
        return stable_hash(self.model_dump(mode="json"))


def object_properties(record: ChunkRecord) -> dict[str, WeaviateField]:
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
    properties: Mapping[str, WeaviateField]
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
    """The minimal live-Weaviate surface the index tooling needs."""

    def is_ready(self) -> bool: ...

    def server_version(self) -> str: ...

    def collection_exists(self, name: str) -> bool: ...

    def collection_config(self, name: str) -> dict[str, object]: ...

    def create_collection(self, schema: MonographEvidenceSchema) -> None: ...

    def delete_collection(self, name: str) -> None: ...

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


def canonical_record_order(records: Sequence[ChunkRecord]) -> tuple[ChunkRecord, ...]:
    """Deterministic canonical order: product, then chunk ID."""
    return tuple(sorted(records, key=lambda record: (record.product.value, record.chunk_id)))


def embed_corpus(
    records: Sequence[ChunkRecord],
    embedder: SyncEmbedder,
    *,
    batch_size: int,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Embed the canonical corpus in deterministic order with bounded batches."""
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
    """Build the immutable index manifest for one corpus embedding run."""
    ordered = canonical_record_order(records)
    counts: dict[str, int] = {}
    for record in ordered:
        counts[record.product.value] = counts.get(record.product.value, 0) + 1
    if mode == "hybrid" and len(vectors) != len(ordered):
        raise ManifestMismatchError("vector count disagrees with canonical record count")
    embedding: EmbeddingManifest | None = None
    if mode == "hybrid":
        from healthcare_rag.retrieval.embedding import (
            EMBEDDED_FIELD,
            EMBEDDING_DIMENSION,
            EMBEDDING_INSTRUCTION,
            EMBEDDING_MODEL_ID,
            EMBEDDING_MODEL_REVISION,
            EMBEDDING_POOLING,
        )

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
    )


def write_index_manifest(path: Path, manifest: WeaviateIndexManifest) -> None:
    """Persist the manifest as canonical JSON (atomic, UTF-8, no BOM)."""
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
    """Outcome of one idempotent reconcile run (deterministic fields only)."""

    created_collection: bool
    upserted: int
    pruned: int
    verified_count: int
    vector_coverage_verified: bool | None = None
    schema_hash: str
    products: dict[str, int]


def _translate_sdk_error(error: Exception) -> WeaviateIndexError:
    """Translate a known SDK/provider failure into the ingestion taxonomy."""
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


class SdkIndexGateway:
    """SDK-backed index-admin operations (create/upsert/fetch/delete)."""

    def __init__(self, client: WeaviateClient, collection: str) -> None:
        self._client = client
        self._collection_name = collection

    def _collection(self) -> Collection:
        """The live collection handle (lazy; the SDK never connects here)."""
        return self._client.collections.get(self._collection_name)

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

    def delete_collection(self, name: str) -> None:
        """Drop a collection for an explicit reset."""
        try:
            self._client.collections.delete(name)
        except Exception as error:
            raise _translate_sdk_error(error) from error

    def upsert_objects(self, objects: Sequence[GatewayObject]) -> None:
        """Idempotent batch upsert by UUID (existing UUIDs are replaced)."""
        try:
            collection = self._collection()
            payload: list[DataObject[Mapping[str, WeaviateField], None]] = [
                DataObject(
                    uuid=obj.uuid,
                    properties=dict(obj.properties),
                    vector={VECTOR_NAME: list(obj.vector)} if obj.vector is not None else None,
                )
                for obj in objects
            ]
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
                    raw: object | None = None
                    if isinstance(item.vector, dict):
                        raw = item.vector.get(VECTOR_NAME)
                    if raw is None:
                        raise WeaviateIndexError("index object carries no monograph vector")
                    if isinstance(raw, (int, float)):
                        vector = (float(raw),)
                    elif isinstance(raw, list):
                        vector = tuple(float(value) for value in raw)
                    else:
                        raise WeaviateIndexError("index object carries a malformed vector")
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


class WeaviateIndexManager:
    """Reconcile operations over the gateway protocol."""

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

    def ensure_schema(self, *, create_if_missing: bool = True, replace: bool = False) -> bool:
        """Create the canonical collection or verify an existing one."""
        name = self._config.collection
        if replace and self._gateway.collection_exists(name):
            self._gateway.delete_collection(name)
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
        """Idempotent upsert by UUIDv5 in canonical order (batch, cancellable)."""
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
        """Delete objects whose evidence IDs (or UUIDs) are not canonical."""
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
        """Count + identity verification; typed failure on any mismatch."""
        count = self._gateway.count_objects()
        if count != manifest.object_count:
            raise ManifestMismatchError(
                f"object count mismatch after reconcile: {count} != {manifest.object_count}"
            )
        fetched = self._gateway.fetch_all_objects(include_vectors=manifest.mode == "hybrid")
        if len(fetched) != manifest.object_count:
            raise ManifestMismatchError("fetched object count disagrees with manifest")
        hybrid = manifest.mode == "hybrid"
        vectors: dict[str, tuple[float, ...]] = {}
        properties: dict[str, Mapping[str, WeaviateField]] = {}
        counts: dict[str, int] = {}
        for obj in fetched:
            evidence_id = str(obj.properties.get("evidence_id", ""))
            product = str(obj.properties.get("product", ""))
            if obj.uuid != evidence_uuid(evidence_id):
                raise ManifestMismatchError("object UUID does not match its evidence ID")
            if evidence_id not in manifest.evidence_ids:
                raise ManifestMismatchError("index contains an evidence ID outside the manifest")
            if evidence_id in vectors:
                raise ManifestMismatchError("index contains a duplicate evidence ID")
            if hybrid:
                if obj.vector is None:
                    raise ManifestMismatchError("index object carries no vector")
                vectors[evidence_id] = obj.vector
            else:
                vectors[evidence_id] = ()
            properties[evidence_id] = obj.properties
            counts[product] = counts.get(product, 0) + 1
        if counts != manifest.products:
            raise ManifestMismatchError("per-product object counts disagree with manifest")
        if hybrid:
            embedding = manifest.embedding
            if embedding is None:
                raise ManifestMismatchError("hybrid index manifest lacks its embedding identity")
            dimension = embedding.identity.dimension
            for evidence_id in manifest.evidence_ids:
                try:
                    validate_embedding_vector(
                        vectors[evidence_id], dimension=dimension, normalize_embeddings=False
                    )
                except EmbeddingVectorError as error:
                    raise ManifestMismatchError(
                        f"index vector fails the pinned embedding contract: {error}"
                    ) from error
            return
        # Lexical mode: verify canonical property identity instead of vector
        # coverage. Retrieval does not request or use stored vectors.
        canonical_properties = {record.chunk_id: object_properties(record) for record in records}
        for evidence_id in manifest.evidence_ids:
            if dict(properties[evidence_id]) != canonical_properties[evidence_id]:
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
        reset_collection: bool = False,
        should_cancel: Callable[[], bool] | None = None,
    ) -> ReconcileReport:
        """One idempotent reconcile: schema, upsert, prune, verify."""
        manifest.verify_self()
        if len(records) != manifest.object_count:
            raise ManifestMismatchError("canonical record count disagrees with manifest")
        if manifest.mode == "hybrid":
            embedding = manifest.embedding
            if embedding is None:
                raise ManifestMismatchError("hybrid index manifest lacks its embedding identity")
            dimension = embedding.identity.dimension
            for vector in vectors:
                try:
                    validate_embedding_vector(
                        vector, dimension=dimension, normalize_embeddings=False
                    )
                except EmbeddingVectorError as error:
                    raise ManifestMismatchError(
                        f"freshly embedded vectors fail the pinned embedding contract: {error}"
                    ) from error
        created = self.ensure_schema(replace=reset_collection)
        self._upsert(manifest, records, vectors, should_cancel)
        pruned = self._prune(manifest) if prune else 0
        self._verify(manifest, records)
        return ReconcileReport(
            created_collection=created,
            upserted=manifest.object_count,
            pruned=pruned,
            verified_count=manifest.object_count,
            vector_coverage_verified=None if manifest.mode == "lexical" else True,
            schema_hash=manifest.schema_hash,
            products=dict(manifest.products),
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


# ---------------------------------------------------------------------------
# One-command public index command: load, create-or-reconcile, upsert/prune,
# verify. ``healthcare-rag index`` is the single operator command for the
# Weaviate index (host Python; no app or model containers). One invocation
# performs mode resolution (auto|lexical|hybrid), corpus load, manifest
# create-or-reconcile, embed-if-capable, upsert-prune, and count+identity
# verification; the manifest is written only after verification passes.
# Typed index failures exit 1, usage/configuration errors exit 2, and
# interruption exits 130.
# ---------------------------------------------------------------------------

logger = logging.getLogger("healthcare_rag.retrieval.indexing")

#: Default pinned manifest location (repo-relative).
DEFAULT_MANIFEST_OUTPUT = Path("artifacts/weaviate-index/manifest.json")

#: Bounded startup probe budget for ``--mode auto``: a short timeout and a
#: single retry, so an unreachable embedding service never blocks the
#: lexical fallback for long.
_AUTO_PROBE_TIMEOUT_SECONDS = 5.0
_AUTO_PROBE_MAX_RETRIES = 1


def _probe_embedding(embedder: TEIEmbedder, base_url: str, expected_model_id: str) -> str | None:
    """Fail closed unless the embedding service is ready with the pinned model."""
    from healthcare_rag.retrieval.embedding import EmbeddingServiceError

    try:
        info = embedder.info()
    except WeaviateIndexError as error:
        raise EmbeddingServiceError(
            f"embedding service unreachable at {base_url}; start the embedding "
            "service for hybrid indexing or use --mode lexical"
        ) from error
    model_id = str(info.get("model_id", "")) or None
    if model_id != expected_model_id:
        raise EmbeddingServiceError("embedding service reports an unexpected model identity")
    return model_id


def _probe_embedding_bounded(embedder: TEIEmbedder, expected_model_id: str) -> str | None:
    """Bounded startup capability probe for ``--mode auto`` (never raises)."""
    try:
        info = embedder.info()
    except WeaviateIndexError:
        return None
    model_id = str(info.get("model_id", "")) or None
    if model_id != expected_model_id:
        return None
    return model_id


def _resolve_manifest(
    manifest_path: Path,
    corpus_manifest: CorpusManifest,
    records: Sequence[ChunkRecord],
    schema: MonographEvidenceSchema,
    vectors: Sequence[Sequence[float]],
    *,
    mode: IndexMode,
    reset: bool,
) -> tuple[WeaviateIndexManifest, bool]:
    """Reuse the pinned manifest or rebuild it (missing, stale, mode-mismatched, or ``--reset``)."""
    if manifest_path.is_file() and not reset:
        manifest = load_index_manifest(manifest_path)
        if (
            manifest.corpus_fingerprint == corpus_manifest.corpus_fingerprint
            and manifest.mode == mode
        ):
            return manifest, False
    return build_manifest(records, corpus_manifest, schema, vectors, mode=mode), True


def run_index(
    *,
    mode: IndexMode,
    embedding_available: bool,
    reset: bool,
    manifest_path: Path,
    config: WeaviateIndexConfig,
    data_dir: Path,
    docs_dir: Path,
    degradation: str | None = None,
    gateway_factory: Callable[[WeaviateIndexConfig], WeaviateGateway] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """CLI entry: run the one index command (auto/reference/hybrid/lexical)."""
    if mode == "hybrid" and not embedding_available:
        from healthcare_rag.retrieval.embedding import EmbeddingServiceError

        raise EmbeddingServiceError(
            "hybrid index mode requires a verified embedding service; start the "
            "embedding service or run with --mode lexical"
        )
    base_url = config.embedding_base_url
    if mode == "hybrid" and base_url is None:
        from healthcare_rag.retrieval.embedding import EmbeddingServiceError

        raise EmbeddingServiceError(
            "hybrid index mode requires a configured embedding service; "
            "set EMBEDDING_BASE_URL or run with --mode lexical"
        )
    corpus_manifest, records = load_corpus(data_dir, docs_dir)
    from healthcare_rag.retrieval.embedding import TEIEmbedder

    embedder = TEIEmbedder(
        # Inert in lexical mode: the embedding service is never contacted.
        base_url or "http://127.0.0.1:8001",
        max_retries=config.max_retries,
        timeout=config.timeout_seconds,
    )
    if mode == "hybrid":
        embedding_model_id = _probe_embedding(
            embedder, base_url or "http://127.0.0.1:8001", config.embedding_reported_model_id
        )
        vectors = embed_corpus(
            records, embedder, batch_size=config.batch_size, should_cancel=should_cancel
        )
    else:
        embedding_model_id = None
        vectors = ()
    manifest, rebuilt = _resolve_manifest(
        manifest_path,
        corpus_manifest,
        records,
        MonographEvidenceSchema(),
        vectors,
        mode=mode,
        reset=reset,
    )
    if gateway_factory is None:
        from healthcare_rag.retrieval.weaviate import build_gateway

        gateway_factory = build_gateway
    manager = WeaviateIndexManager(config, gateway_factory(config), embedder)
    try:
        report = manager.reconcile(
            manifest,
            records,
            vectors,
            prune=True,
            reset_collection=reset,
            should_cancel=should_cancel,
        )
    finally:
        manager.close()
    if rebuilt:
        # Publish the manifest only after the live collection passed count,
        # identity, schema, and (hybrid) vector-coverage verification.
        write_index_manifest(manifest_path, manifest)
    return {
        "status": "ok",
        "mode": mode,
        "embedding_available": embedding_available,
        "degradation": degradation,
        "collection": config.collection,
        "created_collection": report.created_collection,
        "upserted": report.upserted,
        "pruned": report.pruned,
        "verified_count": report.verified_count,
        "vector_coverage_verified": report.vector_coverage_verified,
        "schema_hash": report.schema_hash,
        "products": dict(report.products),
        "corpus_fingerprint": corpus_manifest.corpus_fingerprint,
        "index_fingerprint": manifest.fingerprint,
        "manifest": str(manifest_path),
        "reset": reset,
        "rebuilt_manifest": rebuilt,
        "embedding_model_id": embedding_model_id,
    }


def _render(payload: dict[str, object]) -> str:
    """Concise human rendering of the verified index state (metadata only)."""
    raw_products = payload["products"]
    products_by_key = raw_products if isinstance(raw_products, dict) else {}
    products = ", ".join(f"{key}={value}" for key, value in sorted(products_by_key.items()))
    mode = str(payload["mode"])
    coverage_line = (
        f"verified: {payload['verified_count']} "
        f"vector_coverage_verified: {payload['vector_coverage_verified']}"
        if mode == "hybrid"
        else f"verified: {payload['verified_count']} retrieval: bm25"
    )
    lines = [
        f"index: {payload['status']} (collection {payload['collection']}, mode={mode}, "
        f"rebuilt_manifest={payload['rebuilt_manifest']}, reset={payload['reset']})",
        f"upserted: {payload['upserted']} pruned: {payload['pruned']}",
        coverage_line,
        f"products: {products}",
        f"corpus_fingerprint: {payload['corpus_fingerprint']}",
        f"index_fingerprint: {payload['index_fingerprint']}",
        f"manifest: {payload['manifest']}",
        f"embedding_model_id: {payload['embedding_model_id']}",
        f"mode: {mode}",
    ]
    degradation = payload.get("degradation")
    if degradation is not None:
        lines.append(f"degradation: {degradation}")
    return "\n".join(lines)


def _emit(payload: dict[str, object], output_format: str) -> None:
    """Print the payload in the requested format (text default, sorted JSON)."""
    if output_format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_render(payload))


def build_parser() -> argparse.ArgumentParser:
    """Build the one-command ``index`` parser (``--reset`` rebuilds first)."""
    parser = argparse.ArgumentParser(
        prog="healthcare-rag index",
        description=(
            "One-command Weaviate index: load, create-or-reconcile, "
            "upsert/prune, and count+identity verify the canonical corpus "
            "in hybrid (semantic) or lexical (BM25) mode."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "lexical", "hybrid"),
        default="auto",
        help=(
            "index mode: auto (default) probes the embedding service with a "
            "bounded startup probe and selects hybrid when it is available, "
            "otherwise lexical; lexical builds the sparse-only BM25 index "
            "without any embedding service; hybrid requires the embedding "
            "service and fails closed (exit 1) when it is down or wrong"
        ),
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="rebuild the pinned index manifest from the corpus before reconciling",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "index manifest path (default: $WEAVIATE_INDEX_MANIFEST or "
            "artifacts/weaviate-index/manifest.json)"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="embedding/upsert batch size (default: the index config batch size)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="output format: concise text (default) or the sorted JSON payload",
    )
    return parser


def _index_config(batch_size: int | None, settings: Settings) -> WeaviateIndexConfig:
    """The operator index config: env endpoints, index-tooling timeouts."""
    config = settings.build_weaviate_index_config().model_copy(
        update={"timeout_seconds": 60.0, "max_retries": 3}
    )
    if batch_size is not None:
        config = config.model_copy(update={"batch_size": batch_size})
    return config


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one-command index; 0 = verified, 1 = typed index failure, 2 = usage error."""
    from healthcare_rag.config import REASON_EMBEDDING_UNHEALTHY, Settings

    args = build_parser().parse_args(argv)
    settings = Settings()
    config = _index_config(args.batch_size, settings)
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else (
            settings.weaviate_index_manifest
            if settings.weaviate_index_manifest is not None
            else DEFAULT_MANIFEST_OUTPUT
        )
    )
    if args.mode == "lexical":
        # Explicit lexical: never contact the embedding service.
        mode: IndexMode = "lexical"
        embedding_available = False
        degradation: str | None = None
    elif args.mode == "hybrid":
        # Explicit hybrid: the strict reference path; run_index probes the
        # service and fails closed (exit 1) when it is down or wrong.
        mode = "hybrid"
        embedding_available = True
        degradation = None
    else:
        # Auto: one bounded startup probe decides the mode once -- hybrid
        # when the embedding service is available, otherwise lexical with
        # the machine-readable degradation reason. No mid-operation switch.
        # A blank/unset EMBEDDING_BASE_URL selects lexical without probing.
        if config.embedding_base_url is None:
            mode = "lexical"
            embedding_available = False
            degradation = REASON_EMBEDDING_UNHEALTHY
        else:
            from healthcare_rag.retrieval.embedding import TEIEmbedder

            probe = TEIEmbedder(
                config.embedding_base_url,
                max_retries=_AUTO_PROBE_MAX_RETRIES,
                timeout=_AUTO_PROBE_TIMEOUT_SECONDS,
            )
            if _probe_embedding_bounded(probe, settings.embedding_reported_model_id) is None:
                mode = "lexical"
                embedding_available = False
                degradation = REASON_EMBEDDING_UNHEALTHY
            else:
                mode = "hybrid"
                embedding_available = True
                degradation = None
    try:
        payload = run_index(
            mode=mode,
            embedding_available=embedding_available,
            degradation=degradation,
            reset=args.reset,
            manifest_path=manifest_path,
            config=config,
            data_dir=settings.data_dir,
            docs_dir=settings.docs_dir,
        )
    except WeaviateIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: index operation cancelled", file=sys.stderr)
        return 130
    _emit(payload, args.format)
    return 0
