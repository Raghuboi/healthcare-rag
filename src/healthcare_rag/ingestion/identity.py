"""Single stable algorithms for content/source hashing, chunk identity, and fingerprints.

Every canonical ID, digest, and fingerprint in the system derives from this
module so there is exactly one implementation of each algorithm. The tokenizer
here is also the one the retrieval index uses, which makes ``token_count`` on a
canonical record directly verifiable against the index.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.models import SCHEMA_VERSION, IndexFingerprint

PARSER_VERSION = "docling-2"
CHUNKER_VERSION = "hybrid-1"

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(value: str) -> tuple[str, ...]:
    """Split text into lowercased alphanumeric tokens (lexical tokenizer)."""
    return tuple(_TOKEN.findall(value.casefold()))


def count_tokens(value: str) -> int:
    """Token count of the retrieval text using the shared lexical tokenizer."""
    return len(tokenize(value))


def content_sha256(text: str) -> str:
    """Hash of the canonical authority text as stored (UTF-8 bytes)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_sha256(path: Path) -> str:
    """Hash of the source document bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chunk_id(
    source_hash: str,
    product: Product,
    heading_path: tuple[str, ...],
    text: str,
) -> str:
    """Deterministic, content-addressed canonical chunk identity.

    Identity covers source bytes, parser/chunker provenance, product, heading
    path, and normalized text. It is embedding-free by design: lexical chunk
    identity must not change when an embedding model is (or is not) attached.
    """
    material = "\0".join(
        (
            source_hash,
            PARSER_VERSION,
            CHUNKER_VERSION,
            product.value,
            "/".join(heading_path),
            " ".join(text.split()),
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()[:24]


def make_index_fingerprint(
    *,
    chunk_target: int,
    chunk_overlap: int,
    embedding_model: str | None = None,
) -> IndexFingerprint:
    """Deterministic index configuration fingerprint (lexical index has no embedding)."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "parser_fingerprint": PARSER_VERSION,
        "chunker_fingerprint": CHUNKER_VERSION,
        "embedding_model": embedding_model,
        "chunk_target": chunk_target,
        "chunk_overlap": chunk_overlap,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return IndexFingerprint(
        schema_version=SCHEMA_VERSION,
        parser_fingerprint=PARSER_VERSION,
        chunker_fingerprint=CHUNKER_VERSION,
        embedding_model=embedding_model,
        chunk_target=chunk_target,
        chunk_overlap=chunk_overlap,
        digest=digest,
    )
