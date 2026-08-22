"""Typed chunking experiment configuration and deterministic helpers.

The accepted corpus is never mutated here. Config fingerprints include every
parser, chunker, tokenizer, table, OCR, target, and overlap option that can
materially change a candidate corpus.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from healthcare_rag.ingestion.models import ChunkRecord, IndexFingerprint


class ChunkingConfig(BaseModel):
    """One reviewed candidate configuration."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    kind: Literal["accepted", "docling"]
    chunk_target: int = Field(ge=64)
    chunk_overlap: int = Field(ge=0)
    parser_fingerprint: str = Field(min_length=1)
    chunker_fingerprint: str = Field(min_length=1)
    tokenizer_model: str = Field(min_length=1)
    tokenizer_revision: str = "main"
    merge_peers: bool = True
    repeat_table_header: bool = True
    do_ocr: bool = False
    do_table_structure: bool = True

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingConfig:
        """Reject overlap budgets that cannot fit inside the final chunk target."""
        if self.chunk_overlap >= self.chunk_target:
            raise ValueError("chunk_overlap must be smaller than chunk_target")
        if self.kind == "accepted" and self.id != "legacy":
            raise ValueError("accepted corpus config id must be 'legacy'")
        return self

    @property
    def fingerprint(self) -> str:
        """Hash every material parser/chunker/tokenizer configuration field."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TokenizerLike(Protocol):
    """Minimal tokenizer surface used for overlap accounting."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


class _UniqueKeyLoader(yaml.SafeLoader):
    """Fail closed on duplicate material configuration keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    """Construct one YAML mapping while rejecting duplicate keys."""
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_config(path: Path) -> ChunkingConfig:
    """Load one strict YAML candidate config."""
    try:
        payload = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"chunking config is unreadable: {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"chunking config must be a mapping: {path.name}")
    return ChunkingConfig.model_validate(payload)


def load_configs(directory: Path) -> tuple[tuple[Path, ChunkingConfig], ...]:
    """Load all YAML configs in stable id order and reject duplicate ids."""
    rows = [(path, load_config(path)) for path in sorted(directory.glob("*.yaml"))]
    rows.sort(key=lambda row: row[1].id)
    ids = [config.id for _, config in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunking config ids")
    return tuple(rows)


def candidate_index_fingerprint(config: ChunkingConfig) -> IndexFingerprint:
    """Canonical index fingerprint carrying the complete candidate config digest."""
    return IndexFingerprint(
        parser_fingerprint=config.parser_fingerprint,
        chunker_fingerprint=config.chunker_fingerprint,
        embedding_model=None,
        chunk_target=config.chunk_target,
        chunk_overlap=config.chunk_overlap,
        digest=config.fingerprint,
    )


def contextualize_with_overlap(
    previous_text: str | None,
    contextualized: str,
    *,
    tokenizer: TokenizerLike,
    overlap_tokens: int,
    max_tokens: int | None = None,
) -> str:
    """Prepend a decoded prior-tail to retrieval text, never to authority text.

    ``tokenizer`` is intentionally duck-typed so the production package has no
    default Docling/Transformers import. The optional adapter passes an HF
    tokenizer implementing ``encode`` and ``decode``.
    """
    if previous_text is None or overlap_tokens <= 0:
        return contextualized
    token_ids = tokenizer.encode(previous_text, add_special_tokens=False)
    allowance = overlap_tokens
    if max_tokens is not None:
        base_count = len(tokenizer.encode(contextualized, add_special_tokens=False))
        allowance = max(0, min(overlap_tokens, max_tokens - base_count))
    prefix_ids = token_ids[-allowance:] if allowance else []
    while prefix_ids:
        prefix = tokenizer.decode(prefix_ids, skip_special_tokens=True).strip()
        combined = f"{prefix}\n{contextualized}" if prefix else contextualized
        if max_tokens is None:
            return combined
        combined_count = len(tokenizer.encode(combined, add_special_tokens=False))
        if combined_count <= max_tokens:
            return combined
        overflow = max(1, combined_count - max_tokens)
        prefix_ids = prefix_ids[min(overflow, len(prefix_ids)) :]
    return contextualized


def chunk_statistics(records: tuple[ChunkRecord, ...]) -> dict[str, object]:
    """Content-safe candidate statistics; never include chunk text."""
    token_counts = [record.token_count for record in records]
    ids = [record.chunk_id for record in records]
    page_counts = [len(record.page_numbers) for record in records]
    return {
        "chunk_count": len(records),
        "duplicate_chunk_ids": len(ids) - len(set(ids)),
        "token_count": {
            "min": min(token_counts, default=0),
            "max": max(token_counts, default=0),
            "mean": (sum(token_counts) / len(token_counts) if token_counts else 0.0),
        },
        "chunks_with_pages": sum(count > 0 for count in page_counts),
    }
