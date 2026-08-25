"""Stable content fingerprints for the retrieval index."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import uuid
from collections.abc import Sequence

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
    """Stable content hash (unicode-normalized, no BOM)."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def evidence_uuid(evidence_id: str) -> uuid.UUID:
    """Deterministic UUIDv5 object identity for a canonical evidence ID."""
    return uuid.uuid5(EVIDENCE_UUID_NAMESPACE, evidence_id)


def vector_checksum(vectors: Sequence[Sequence[float]]) -> str:
    """Hash ordered vectors after stable millipoint quantization.

    TEI CPU inference can vary at the float32 least-significant-bit level for
    identical inputs. Quantizing normalized vectors to signed millipoints
    preserves meaningful index drift detection while making a rebuild under
    the same pinned model reproducible.
    """
    digest = hashlib.sha256()
    digest.update(b"quantized-int16-millipoint-v1\0")
    for vector in vectors:
        quantized = tuple(round(value * 1000) for value in vector)
        digest.update(struct.pack("<I", len(quantized)))
        digest.update(struct.pack(f"<{len(quantized)}h", *quantized))
    return digest.hexdigest()


def validate_embedding_vector(
    vector: Sequence[float],
    *,
    dimension: int,
    normalize_embeddings: bool = True,
) -> tuple[float, ...]:
    """Validate one embedding against the pinned identity contract."""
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
