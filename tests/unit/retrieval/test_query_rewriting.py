"""QueryRewrite value and QueryRewriter protocol contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_planning import MAX_VARIANT_TOKENS
from healthcare_rag.retrieval.query_rewriting import (
    MAX_LEXICAL_QUERIES,
    MAX_MUST_INCLUDE_TERMS,
    MAX_SECTION_HINTS,
    MAX_SEMANTIC_QUERIES,
    REWRITE_SCHEMA_VERSION,
    QueryRewrite,
    StructuredQueryRewrite,
    dedupe_rewrite_channels,
)


def _rewrite(**overrides: object) -> QueryRewrite:
    text = "how should i store lipitor"
    values: dict[str, object] = {"kind": "original", "text": text, "tokens": tokenize(text)}
    values.update(overrides)
    return QueryRewrite(**values)


def test_query_rewrite_rejects_unknown_kind_and_empty_values() -> None:
    with pytest.raises(ValidationError):
        _rewrite(kind="paraphrase")
    with pytest.raises(ValidationError):
        QueryRewrite(kind="original", text="", tokens=())
    with pytest.raises(ValidationError):
        QueryRewrite(kind="original", text="  ", tokens=())


class _OriginalOnlyRewriter:
    """No-op QueryRewriter stand-in: the untouched original is the only rewrite."""

    async def rewrite(self, query: str) -> tuple[QueryRewrite, ...]:
        return (QueryRewrite(kind="original", text=query, tokens=tokenize(query)),)


@pytest.mark.asyncio
async def test_noop_rewriter_keeps_the_original_first() -> None:
    rewrites = await _OriginalOnlyRewriter().rewrite("how should I store Lipitor?")
    assert len(rewrites) == 1
    assert rewrites[0].kind == "original"
    assert rewrites[0].text == "how should I store Lipitor?"


def _structured(**overrides: object) -> StructuredQueryRewrite:
    values: dict[str, object] = {
        "original": "At what temperature should atorvastatin be kept?",
        "lexical_queries": (),
        "semantic_queries": ("what temperature is lipitor stored at",),
        "section_hints": (),
        "must_include_terms": (),
        "explanation_code": "synonym_expansion",
        "rewrite_version": REWRITE_SCHEMA_VERSION,
    }
    values.update(overrides)
    return StructuredQueryRewrite(**values)


def test_structured_rewrite_keeps_original_mandatory_and_first() -> None:
    assert _structured().original
    with pytest.raises(ValidationError):
        _structured(original="")
    with pytest.raises(ValidationError):
        _structured(original="   ")


def test_structured_rewrite_rejects_schema_version_drift() -> None:
    with pytest.raises(ValidationError, match="schema version mismatch"):
        _structured(rewrite_version="2")


def test_structured_rewrite_bounds_entry_counts_and_tokens() -> None:
    with pytest.raises(ValidationError):
        _structured(semantic_queries=tuple(f"query {i}" for i in range(MAX_SEMANTIC_QUERIES + 1)))
    with pytest.raises(ValidationError):
        _structured(lexical_queries=tuple(f"query {i}" for i in range(MAX_LEXICAL_QUERIES + 1)))
    with pytest.raises(ValidationError):
        _structured(section_hints=tuple(f"hint {i}" for i in range(MAX_SECTION_HINTS + 1)))
    with pytest.raises(ValidationError):
        _structured(
            must_include_terms=tuple(f"term {i}" for i in range(MAX_MUST_INCLUDE_TERMS + 1))
        )
    with pytest.raises(ValidationError):
        _structured(
            semantic_queries=(" ".join(f"token{i}" for i in range(MAX_VARIANT_TOKENS + 1)),)
        )
    with pytest.raises(ValidationError):
        _structured(semantic_queries=("  ",))
    with pytest.raises(ValidationError):
        _structured(semantic_queries=(42,))


def test_structured_rewrite_removes_bag_of_words_duplicates() -> None:
    rewrite = _structured(
        semantic_queries=(
            "what temperature should atorvastatin be kept at",
            "what temperature is lipitor stored at",
        )
    )
    assert rewrite.semantic_queries == ("what temperature is lipitor stored at",)


def test_structured_rewrite_removes_cross_channel_duplicates() -> None:
    rewrite = _structured(
        lexical_queries=("lipitor storage temperature",),
        semantic_queries=("storage temperature lipitor",),
    )
    assert rewrite.lexical_queries == ("lipitor storage temperature",)
    assert rewrite.semantic_queries == ()
    lexical, semantic, hints, terms = dedupe_rewrite_channels(
        "what is the dose of lipitor",
        lexical_queries=("lipitor dose", "lipitor dose"),
        semantic_queries=("dose lipitor",),
        section_hints=("adverse reactions",),
        must_include_terms=("dose",),
    )
    assert lexical == ("lipitor dose",)
    assert semantic == ()
    assert hints == ("adverse reactions",)
    assert terms == ("dose",)


def test_structured_rewrite_rejects_product_change() -> None:
    with pytest.raises(ValidationError, match="rewrite rejected: product-change"):
        _structured(semantic_queries=("metformin storage temperature",))
    with pytest.raises(ValidationError, match="rewrite rejected: product-change"):
        _structured(semantic_queries=("glucophage storage",))


class _SemanticRewriterStandIn:
    """SemanticQueryRewriter stand-in: original-only structured rewrite."""

    async def rewrite(
        self, query: str, *, products: tuple[Product, ...] = ()
    ) -> StructuredQueryRewrite:
        return StructuredQueryRewrite(
            original=query, explanation_code="original", rewrite_version=REWRITE_SCHEMA_VERSION
        )
