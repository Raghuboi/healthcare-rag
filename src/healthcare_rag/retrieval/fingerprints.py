"""Deterministic fingerprint, UUID, and vector-identity primitives.

This module is the single implementation home for the byte-level
determinism the Weaviate index relies on:

- ``stable_hash`` / ``canonical_json_bytes`` — sorted-key canonical JSON
  hashing, so any digest is independent of dict ordering and whitespace;
- ``evidence_uuid`` — the UUIDv5 scheme that maps a canonical evidence ID
  (the 24-hex chunk ID from ``ingestion/identity.py``) to the stable object
  UUID used by the Weaviate collection. The namespace is a fixed constant
  derived from the product identity string below, so re-indexing the same
  corpus always produces the same object UUIDs (idempotent upsert by UUID)
  and the mapping is verifiable in both directions;
- ``vector_checksum`` — SHA-256 over the concatenated little-endian float32
  bytes of every vector in a fixed order, so a manifest can pin the exact
  vectors an index was built with and reconcile can detect model drift;
- ``validate_embedding_vector`` — the dimension/finiteness/normalization
  contract every produced vector must satisfy (fail closed before any
  vector reaches the index).

Everything here is pure and dependency-free (stdlib plus the strict domain
model), so ingestion tooling and the Weaviate adapter share one identity
contract without importing each other.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import uuid
from collections.abc import Sequence

from healthcare_rag.domain.strict import StrictModel

# Fixed UUIDv5 namespace for evidence object IDs: uuid5(DNS,
# "healthcare-rag.monograph-evidence.v1"). Changing this constant changes
# every object UUID in the index (a full re-index), so it is frozen.
EVIDENCE_UUID_NAMESPACE = uuid.UUID("e343b17a-4589-579b-a6f9-9fc75ba8a7c3")

# Accepted tolerance for the L2 norm of a normalized embedding. The pinned
# Qwen3-Embedding-0.6B TEI endpoint returns exactly unit-norm vectors
# (observed norm 1.0000000076); the tolerance only absorbs float rounding.
NORMALIZED_NORM_TOLERANCE = 1e-3


class EmbeddingVectorError(ValueError):
    """A vector failed the embedding identity contract (dimension/norm/finite)."""


def canonical_json_bytes(payload: object) -> bytes:
    """Serialize a payload as sorted-key compact JSON UTF-8 bytes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_hash(payload: object) -> str:
    """SHA-256 hex digest of the canonical JSON serialization of ``payload``."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def evidence_uuid(evidence_id: str) -> uuid.UUID:
    """Deterministic UUIDv5 object identity for a canonical evidence ID.

    The same evidence ID always maps to the same UUID, and the UUID is
    namespaced so it can never collide with a UUID from another scheme.
    """
    return uuid.uuid5(EVIDENCE_UUID_NAMESPACE, evidence_id)


def vector_checksum(vectors: Sequence[Sequence[float]]) -> str:
    """SHA-256 over concatenated float32 little-endian bytes, in order.

    The checksum is order-sensitive: vectors must be supplied in the same
    canonical order the manifest lists its evidence IDs, so a reordered or
    drifted vector set produces a different digest.
    """
    digest = hashlib.sha256()
    for vector in vectors:
        digest.update(struct.pack(f"<{len(vector)}f", *vector))
    return digest.hexdigest()


def validate_embedding_vector(
    vector: Sequence[float],
    *,
    dimension: int,
    normalize_embeddings: bool = True,
) -> tuple[float, ...]:
    """Validate one embedding against the pinned identity contract.

    Returns the vector as a tuple of floats when it has exactly
    ``dimension`` entries, every entry is finite, and (when normalization is
    required) its L2 norm is within ``NORMALIZED_NORM_TOLERANCE`` of 1.0.
    Any violation raises :class:`EmbeddingVectorError` — fail closed before
    a malformed vector can reach the index or a distance computation.
    """
    if len(vector) != dimension:
        raise EmbeddingVectorError(
            f"embedding dimension mismatch: expected {dimension}, got {len(vector)}"
        )
    values = tuple(float(value) for value in vector)
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingVectorError("embedding contains non-finite values")
    if normalize_embeddings:
        norm = math.sqrt(sum(value * value for value in values))
        if abs(norm - 1.0) > NORMALIZED_NORM_TOLERANCE:
            raise EmbeddingVectorError(
                f"embedding is not normalized (L2 norm {norm:.6f}); cosine semantics required"
            )
    return values


def strict_model_hash(model: StrictModel) -> str:
    """Stable SHA-256 over a strict model's canonical JSON dump."""
    return stable_hash(model.model_dump(mode="json"))
