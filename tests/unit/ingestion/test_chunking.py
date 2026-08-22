"""Chunking candidate configuration and fingerprint contracts."""

from pathlib import Path

import pytest

from healthcare_rag.ingestion.chunking import (
    ChunkingConfig,
    candidate_index_fingerprint,
    contextualize_with_overlap,
    load_configs,
)
from tests.support.paths import REPO_ROOT


class WordTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(f"t{token_id}" for token_id in token_ids)


def test_config_roster_is_deterministic_and_complete() -> None:
    rows = load_configs(REPO_ROOT / "configs" / "chunking")
    assert [config.id for _, config in rows] == [
        "legacy",
        "structured-384",
        "structured-512",
        "structured-768",
    ]
    assert len({config.fingerprint for _, config in rows}) == 4


def test_fingerprint_changes_for_material_config() -> None:
    base = ChunkingConfig.model_validate(
        {
            "schema_version": 1,
            "id": "structured-512",
            "kind": "docling",
            "chunk_target": 512,
            "chunk_overlap": 64,
            "parser_fingerprint": "parser",
            "chunker_fingerprint": "chunker",
            "tokenizer_model": "tokenizer",
        }
    )
    changed = base.model_copy(update={"chunk_target": 768, "id": "structured-768"})
    assert base.fingerprint != changed.fingerprint
    assert candidate_index_fingerprint(base).digest == base.fingerprint


def test_overlap_is_retrieval_context_only_and_respects_target() -> None:
    result = contextualize_with_overlap(
        "one two three four",
        "current chunk",
        tokenizer=WordTokenizer(),
        overlap_tokens=3,
        max_tokens=4,
    )
    assert result == "t2 t3\ncurrent chunk"
    assert len(result.split()) == 4


def test_overlap_must_be_smaller_than_target() -> None:
    with pytest.raises(ValueError, match="smaller"):
        ChunkingConfig.model_validate(
            {
                "schema_version": 1,
                "id": "bad",
                "kind": "docling",
                "chunk_target": 64,
                "chunk_overlap": 64,
                "parser_fingerprint": "parser",
                "chunker_fingerprint": "chunker",
                "tokenizer_model": "tokenizer",
            }
        )


def test_config_paths_are_yaml_only(tmp_path: Path) -> None:
    (tmp_path / "ignored.txt").write_text("not a config")
    assert load_configs(tmp_path) == ()


def test_duplicate_config_key_fails_closed(tmp_path: Path) -> None:
    config = tmp_path / "duplicate.yaml"
    config.write_text("schema_version: 1\nid: first\nid: second\n")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_configs(tmp_path)
